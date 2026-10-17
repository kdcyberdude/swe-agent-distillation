"""Freeze, CPU-check and optionally queue one bounded full-model diagnostic."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from base import ART, IMAGE, ROOT, UUID, sha, write
from run import LABEL, OUTPUT

HERE = Path(__file__).resolve().parent
REC = ROOT / 'benchmarks/inference_records/performance/adk_inference_20m_20261016'
PREP = REC / 'preparation/mpk_cpu/e2b/full_step_v69'
SOURCE = ART / 'attention_runtime_v66/source'


def main(admit):
    if os.environ.get('CUDA_VISIBLE_DEVICES', '') != '':
        raise ValueError('CPU-only preparation')
    bundle = ART / 'e2b_full_step_candidate_v69'
    proof = ART / 'e2b_full_step_preparation_v69/CPU'
    if bundle.exists() or OUTPUT.exists() or PREP.exists():
        raise ValueError('New immutable model attempt required')
    proof.mkdir(exist_ok=False)
    source_files = [path for path in HERE.rglob('*') if path.is_file() and '__pycache__' not in path.parts]
    pins = {str(path): sha(path) for path in source_files}
    tests = [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', str(HERE), '-p', 'test_*.py', '-v']
    result = subprocess.run(tests, capture_output=True, text=True, timeout=30)
    write(proof / 'tests.json', dict(command=tests, returncode=result.returncode, stdout=result.stdout, stderr=result.stderr))
    result.check_returncode()
    shutil.copytree(HERE, bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    prior = json.loads((ART / 'e2b_native_previous_copy_candidate_v45/spec.json').read_text())
    for name, digest in prior['source_sha256'].items():
        if sha(name) != digest:
            raise ValueError('Original V45 input/source changed')
    sealed = json.loads((SOURCE.parent / 'sealed_manifest.json').read_text())
    if not all(sha(SOURCE / name) == digest for name, digest in sealed['files_sha256'].items()):
        raise ValueError('Sealed runtime33 changed')
    operation = REC / 'e2b_compiled_gelu_rounding_v51/closed_audit.json'
    compile_audit = REC / 'preparation/mpk_cpu/e2b/attention_model_build_v66/closed_audit.json'
    attention_audit = REC / 'e2b_attention_warp_v65/closed_audit.json'
    export = REC / 'preparation/mpk_cpu/e2b/native_prefill_export_v55/CPU/result.json'
    metadata_CPU = REC / 'preparation/mpk_cpu/e2b/metadata_guard_v68/closed_audit.json'
    metadata_module = ART / 'e2b_metadata_guard_CPU_v68/build/e2b_metadata_guard_v68.so'
    raw_state = REC / 'e2b_native_previous_copy_v45/generation/state/state.json'
    controls = REC / 'e2b_native_previous_copy_v45/generation/outputs.jsonl'
    dependency_manifest = ART / 'runtime_dependencies_v2/manifest.json'
    external = [operation, compile_audit, attention_audit, metadata_CPU, metadata_module, export, raw_state, controls, dependency_manifest,
        Path(prior['input']), Path(prior['reference']), Path(prior['cache_manifest'])]
    source_map = {str(path): sha(path) for path in bundle.rglob('*') if path.is_file()}
    source_map.update({str(SOURCE / name): digest for name, digest in sealed['files_sha256'].items()})
    source_map.update({str(path): sha(path) for path in external})
    factory = json.loads((ART / 'e2b_mpk_screen_candidate_v18/factory_spec.json').read_text())
    factory.update(metadata_guard_module=str(metadata_module),queue_label=LABEL, output_dir=str(OUTPUT / 'mpk'), trace_name=str(OUTPUT / 'mpk/trace'),
        mirage_python_path=str(SOURCE / 'python'), stage_extension_path=str(SOURCE / 'python/mirage/core.cpython-312-x86_64-linux-gnu.so'),
        profiler_header_path=str(SOURCE / 'include/mirage/persistent_kernel/profiler.h'),
        persistent_header_path=str(SOURCE / 'include/mirage/persistent_kernel/persistent_kernel.cuh'),
        task_registry_header_path=str(SOURCE / 'include/mirage/persistent_kernel/runtime_header.h'), source_sha256=source_map)
    factory_path = bundle / 'factory_spec.json'
    write(factory_path, factory)
    spec = {key: value for key, value in prior.items() if key not in ('source_sha256', 'label', 'bundle', 'output', 'container')}
    spec.update(schema='e2b-full-step/v69', timeout_seconds=450, label=LABEL, bundle=str(bundle), output=str(OUTPUT),
        container='e2b-full-step-v69', runtime_source=str(SOURCE), dependencies=str(ART / 'runtime_dependencies_v2/python_deps'),
        factory_spec=str(factory_path), operation_audit=str(operation), compile_audit=str(compile_audit), attention_audit=str(attention_audit), export_CPU=str(export),
        raw_state=str(raw_state), control_outputs=str(controls), metadata_guard_CPU=str(metadata_CPU))
    abi = json.loads((ART / 'e2b_full_step_preparation_v69/native_logits_ABI.json').read_text())
    for row in abi['files']:
        spec['image_sources']['/usr/local/lib/python3.12/dist-packages/vllm/' + row['path']] = row['sha256']
    mounts = spec['mounts'] + [str(SOURCE.parent), str(dependency_manifest.parent)] + [str(path) for path in external]
    mounts += [str((SOURCE / 'deps' / name).resolve()) for name in ('cutlass', 'json', 'z3')]
    spec['mounts'] = sorted(set(mounts))
    spec['source_sha256'] = dict(source_map, **{str(factory_path): sha(factory_path)})
    path = bundle / 'spec.json'
    write(path, spec)
    entry = ROOT / 'benchmarks/training_perf/inference_e2b_full_step.py'
    command = ['/usr/bin/python3', str(entry), '--spec', str(path), '--spec-sha256', sha(path)]
    result = subprocess.run(command + ['--check'], capture_output=True, text=True, timeout=30)
    write(proof / 'host_entry.json', dict(command=command + ['--check'], returncode=result.returncode, stdout=result.stdout, stderr=result.stderr))
    result.check_returncode()
    image = ['docker', 'run', '--rm', '--network', 'none', '--cpus', '1', '--cpuset-cpus', '31', '--memory', '2g',
        '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'PYTHONDONTWRITEBYTECODE=1']
    for mount in [bundle, entry] + [Path(name) for name in spec['mounts']]:
        image += ['--mount', f'type=bind,source={mount},target={mount},readonly']
    image += ['--entrypoint', '/usr/bin/python3', IMAGE, '-B', str(entry)] + command[2:] + ['--check']
    result = subprocess.run(image, capture_output=True, text=True, timeout=30)
    write(proof / 'image_entry.json', dict(command=image, returncode=result.returncode, stdout=result.stdout, stderr=result.stderr))
    result.check_returncode()
    if pins != {str(path): sha(path) for path in source_files}:
        raise ValueError('Sources changed during preparation')
    write(proof / 'result.json', dict(passed=True, CPU_cases=15, actual_image_spec_passed=True,
        source_sha256=pins, CUDA_calls=0, model_startups=0, GPU_jobs=0,
        spec_sha256=sha(path), full_model_qualified=False, speed_qualified=False))
    PREP.mkdir()
    shutil.copytree(bundle, PREP / 'sources')
    shutil.copytree(proof, PREP / 'CPU')
    shutil.copyfile(ART / 'e2b_full_step_preparation_v69/native_logits_ABI.json', PREP / 'native_logits_ABI.json')
    queue = ROOT / 'benchmarks/training_perf/gpu_queue.py'
    state = json.loads(subprocess.check_output([sys.executable, '-B', str(queue), 'status'], text=True))
    write(PREP / 'primary_queue_check.json', state)
    if state['paused'] or state['sensing_error'] is not None:
        raise ValueError('Queue unavailable')
    files = [entry] + [item for item in PREP.rglob('*') if item.is_file()]
    job = dict(label=LABEL, kind='diagnostic', gpus=[1], cpu_threads=10, worker_threads=1,
        max_ram_gib=40, timeout_seconds=540, command=command,
        source_sha256={str(item): sha(item) for item in files},
        decision='V69 additionally installs the pinned V68 native metadata checker after full Python metadata/capacity/alias validation and a matching snapshot recheck. Every field and current tensor mapping/position is still checked every token in C++; identical metadata preserves initial alias validity. All request/thread/stream/epoch/token/cap/cancel/export-lifetime checks remain. V68 actual pinned-image CPU extension passes11 mutation/alias tests, no CUDA. V67 mean debug19.24ms includes13.98ms launch/sync, so thousands of per-token Python calls are the measured host target. Three new CPU bridge-routing/lease rejection tests prove guard delegation cannot bypass request checks. V69 connects the V65 four-position same-tree attention header through newly sealed runtime66,893 files with one changed header. V65 actual local/global/shared attention outputs exactly equal current/captured BF16 and native-vLLM/independent scalar-FP64 checks pass; operation screen1.7x local/1.21x global. V66 full-worker SM89/120 compile/resources/dependencies pass with zero spills and99600-byte shared total. All V60 host checks,64/4 geometry, precise GELU, model graph and native policy remain unchanged. Full model timing/quality must be checked; operation gains cannot be promoted. All tensor inspections and GPU profiling remain. Record per-step launch/sync upper bounds. Fresh same-process native-reference E2B model-step diagnostic after V56-V58 demonstrated historical greedy text variability before Mirage. Use stock native worker with original frozen request/warming sequence, precision, caps, seeds and settings; record historical differences as diagnostics. Reuse qualified V51 GELU evidence instead of activation recapture. Require621 original loaded tensor bytes exact. Native cap2 must match fresh target first2 tokens; cap1 must match first; verify15 exported KV owners exactly against native physical pages. Bind live original tensors to V52 graph/sealed runtime66 with V66 closed launch resources,64workers/4local schedulers,no fast math. Preserve original None/empty suppression and greedy sampling. Save first real logits/full task trace; stop first fresh-native token divergence or >4x slowdown after8 steps excluding first trace. Nine controls+2 diagnostic native tokens+1 prefill token+at most511 actual model steps. Docker8CPU32GiB450s,parent480s,queue10CPU40GiB540s,GPU1 UUID only,GPU6 excluded. Fifteen CPU cases and pinned-image validation required. Diagnostic cannot establish quality/performance; historical failures and final functional/600s requirements remain. No automatic successor.')
    job_path = PREP / 'job.json'
    write(job_path, job)
    if admit:
        result = subprocess.run([sys.executable, '-B', str(queue), 'enqueue', str(job_path)], check=True, capture_output=True, text=True)
        write(PREP / 'admission.json', dict(submitted=True, spec_sha256=sha(path), stdout=result.stdout))
    print(json.dumps(dict(prepared=True, admitted=admit, label=LABEL, spec_sha256=sha(path), CPU_cases=15)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--admit', action='store_true')
    main(parser.parse_args().admit)
