"""Freeze a native-only observation diagnostic; never enqueue or use a GPU."""
import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(HERE))
from run import ART, IMAGE, UUID, command, read_spec, sha, write
sys.path.insert(0, str(HERE.parents[1] / 'review/e2b_cuda_graph_observation_v28'))
from inventory import audit


def main():
    bundle = ART / 'e2b_native_boundary_candidate_v31'
    output = ART / 'e2b_native_boundary_v31'
    if bundle.exists() or output.exists(): raise ValueError('New immutable paths required')
    bundle.mkdir()
    for name in ('observer.py', 'native_worker.py', 'run.py'):
        shutil.copy2(HERE / name, bundle / name)
    shutil.copy2(HERE.parents[1] / 'review/e2b_cuda_graph_observation_v28/identity.py', bundle / 'identity.py')
    shutil.copy2(HERE.parents[1] / 'e2b_admission_v1/gates.py', bundle / 'gates.py')
    shutil.copy2(ROOT / 'benchmarks/training_perf/inference_e2b_native_identity.py', bundle / 'inference_e2b_native_identity.py')
    write(bundle / 'inventory.json', audit())
    # Only read source bytes in the actual pinned image. No Torch import,
    # platform initialization, device visibility or model construction.
    relative = ['torch/version.py', 'torch/_inductor/codecache.py', 'torch/_inductor/output_code.py',
        'torch/_inductor/runtime/triton_heuristics.py', 'vllm/compilation/cuda_graph.py',
        'vllm/v1/worker/gpu_worker.py', 'vllm/v1/worker/gpu_model_runner.py', 'vllm/config/parallel.py']
    code = 'import json,hashlib;from pathlib import Path;p=Path("/usr/local/lib/python3.12/dist-packages");print(json.dumps({str(p/f):hashlib.sha256((p/f).read_bytes()).hexdigest() for f in ' + repr(relative) + '}))'
    probe_command = ['docker', 'run', '--rm', '--network', 'none', '--cpus', '1', '--memory', '1g', '--entrypoint', '/usr/bin/python3', IMAGE, '-c', code]
    result = subprocess.run(probe_command, capture_output=True, text=True, timeout=30, check=True)
    image_sources = json.loads(result.stdout)
    for name, value in image_sources.items():
        host = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages' / Path(name).relative_to('/usr/local/lib/python3.12/dist-packages')
        if sha(host) != value: raise ValueError('Host/source-audited runtime differs from pinned image: ' + name)
    write(bundle / 'image_source_proof.json', dict(passed=True, image=IMAGE, command=probe_command, source_sha256=image_sources, Torch_imported=False, CUDA_calls=0))
    input_path = ART / 'e2b_offline_batch85_v1/input_contract.json'
    reference = ART / 'e2b_mpk_screen_preparation_v2/reference335.json'
    cache = ART / 'e2b_closed_native_compile_cache_v1'
    model = Path(json.loads(input_path.read_text())['config']['model'])
    pins = [p for p in bundle.iterdir() if p.is_file()] + [input_path, reference, cache / 'manifest.json', model / 'config.json']
    label = 'adk-e2b-native-boundary-20261017-v31'
    spec = dict(schema='e2b-native-boundary/v31', uuid=UUID, image=IMAGE, label=label,
        bundle=str(bundle), output=str(output), container='e2b-native-boundary-v31',
        responses=9, timeout_seconds=600, input=str(input_path), reference=str(reference),
        cache_seed=str(cache), cache_manifest=str(cache / 'manifest.json'), image_sources=image_sources,
        mounts=[str(input_path), str(reference), str(cache / 'manifest.json'), str(model)],
        source_sha256={str(p): sha(p) for p in pins})
    path = bundle / 'spec.json'; write(path, spec)
    sys.path.insert(0, str(bundle))
    read_spec(path, sha(path))
    for p in bundle.glob('*.py'): ast.parse(p.read_text())
    write(bundle / 'proposed_command.json', dict(command=command(spec, path, sha(path)), GPU_admitted=False))
    prep = ROOT / 'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/mpk_cpu/e2b/native_boundary_v31'
    prep.mkdir(parents=True, exist_ok=True)
    shutil.copytree(bundle, prep / 'sources', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    entry = ROOT / 'benchmarks/training_perf/inference_e2b_native_boundary.py'
    job = dict(label=label, kind='diagnostic', gpus=[1], cpu_threads=10, worker_threads=1, max_ram_gib=40, timeout_seconds=700,
        command=['/usr/bin/python3', str(entry), '--spec', str(path), '--spec-sha256', sha(path)],
        source_sha256={str(entry): sha(entry), str(HERE / 'prepare.py'): sha(HERE / 'prepare.py'),
            **{str(p): sha(p) for p in (prep / 'sources').iterdir() if p.is_file()}},
        decision='Native-only original E2B BF16 GPU1 MP0 observation. Exactly original B6 then firstthree B1 controls; original335 target/natural512/greedy/seedNone/engine42/.8/APCoff/32K unchanged. Only loaded Python Runner launch-boundary copies added after mathcompile, before original capture. Original cached mathsource/IR/kernelobjects reused; no Dynamo hooks or new mathcompilation. Actual gate/downweight pointers bind layer0/15; owned six materialized BF16 output buffers/count/epoch/position. Original335 gate precedes export; exact334 replay counts/actualposition/native stream/CUBIN identity required. Fused norm and RoPE inputs unavailable, so no fulloperation/model/Mirage/speed/quality claim or automatic GPU successor. Docker8CPU32GiB600s, queue10CPU40GiB700s; excludes6. Reuse validated1174-file closedprivate cache. All previous native/observer failures binding.')
    write(prep / 'proposed_job.json', job)
    write(prep / 'preparation.json', dict(prepared=True, GPU_admitted=False, bundle=str(bundle), output=str(output), spec_sha256=sha(path), image_source_files=len(image_sources), frozen_wrappers=8, materialized_boundaries=6, original335_gate_preserved=True, fused_inputs_available=False))
    print(json.dumps(dict(prepared=True, GPU_admitted=False, spec=str(path), spec_sha256=sha(path), job=str(prep / 'proposed_job.json'))))


if __name__ == '__main__': main()
