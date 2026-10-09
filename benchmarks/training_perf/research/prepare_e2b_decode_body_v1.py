"""Create-only CPU gates and one-GPU cached-decode diagnostic recipe."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
from gpu_queue import validate


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, value):
    with path.open('x') as stream: json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')


def main():
    os.sched_setaffinity(0, [28, 29]); started = time.monotonic()
    queue = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs'
    original_path = HERE / 'e2b_actor_density_v6_packet.json'
    original = json.loads(original_path.read_text())
    job = queue / 'e2b_actual_actor_native_density_v6'
    retained = json.loads((job / 'retained-density-readout-v6.json').read_text())
    assert retained['status'] == 'FIRST_RETAINED_DECODED_CASE_REJECTED_UNCHANGED_MAX_GATE'
    sample = json.loads((job / 'worker/base-ordinary_tool-sample.json').read_text())
    request = {**sample['request'], 'request_id': 'e2b-decode-body-v1-base-ordinary_tool'}
    parsed = json.loads(sample['response_utf8'])['choices'][0]
    generated = parsed['token_ids']; row = retained['retained_case']['decoded_vs_native']
    assert len(request['prompt']) == 91 and len(generated) == 32
    files = ['e2b_decode_body_witness_v1.py', 'e2b_decode_body_trace_v1.py', 'e2b_owner_snapshot_v1.py',
        'test_e2b_decode_body_v1.py', 'prepare_e2b_decode_body_v1.py']
    for name in files: ast.parse((HERE / name).read_text())
    cpu = HERE / 'e2b-decode-body-cpu-v1'; cpu.mkdir()
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1',
        'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'PYTHONPATH': str(HERE)}
    command = [str(ROOT / 'benchmarks/.venv/bin/python'), '-m', 'unittest', '-v', 'test_e2b_decode_body_v1']
    result = subprocess.run(command, env=env, text=True, capture_output=True, timeout=120)
    receipt = {'status': 'PASS' if result.returncode == 0 else 'FAIL', 'tests': 3, 'command': command,
        'exit_code': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr,
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - started,
        'peak_child_RSS_bytes': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024,
        'GPU_execution': False, 'model_loaded': False, 'runtime_qualification_earned': False}
    write(cpu / 'receipt.json', receipt)
    assert result.returncode == 0 and receipt['peak_child_RSS_bytes'] <= 2 * 2**30
    sources = dict(original['source_sha256'])
    body_job = queue / 'e2b_actual_actor_body_head_trace_v3'
    paths = [HERE / name for name in files] + [original_path, cpu / 'receipt.json',
        HERE / 'e2b_actor_body_witness_v3.py', HERE / 'analyze_e2b_density_v6.py',
        HERE / 'e2b-first-norm-fp64-v1-readout.json', job / 'job.json', job / 'launch.json', job / 'receipt.json',
        job / 'retained-density-readout-v6.json', job / 'worker/base-ordinary_tool-sample.json',
        job / 'worker/base-ordinary_tool-sampler.json', job / 'worker/base-ordinary_tool-arm.json',
        job / 'worker/realized-head.json', job / 'worker/density-diagnostic.json',
        body_job / 'worker/actor-body.safetensors', body_job / 'worker/native-body.safetensors']
    sources.update({str(p): sha(p) for p in paths})
    native_body = json.loads((body_job / 'worker/native-body.json').read_text())
    overrides = list(original['actor_overrides'])
    overrides[overrides.index('--worker-extension-cls') + 1] = 'e2b_decode_body_witness_v1.DecodeWitness'
    plan = {'schema': 'e2b_cached_decode_localization_plan_v1', 'prepared_only': True,
        'basis': 'Retained V6 same123IDs fail max.1522794664; source-bound FP32 prefill/head already localized, no native reload needed',
        'request': {'prompt_tokens': 91, 'generated_actions': 32, 'predictor_position': 121, 'target_position': 122},
        'changes': ['Read-only target-only body/head observer', 'NVML followed by fresh ancestry; save exact offender before strict rejection'],
        'body_head_math_or_sampling_changes': False, 'native_GPU2_loaded': False,
        'comparison_contract': 'One cached decode row versus same-token retained native fullprefill and actor fullprefill row121; firstnorm common-input proof independent',
        'predeclared_density_gates': original['thresholds'],
        'head_only_forward_reference_gate': {'max_abs_selected_logprob_error': .005,
            'scope': 'Optional CPU same represented actual hidden/BF16 checkpoint head FP64 calculation; original density limits unchanged'},
        'capture_checks': ['Actual request/internal-ID+prompt binding', 'Each cached output-token prefix and positions exact',
            '32 returned IDs/sampler steps/terminal exact', 'All35 decoder one-row callbacks',
            'Actual FP32 head fields and full resident BF16 head weight SHA', 'Head input equals actual final norm output',
            'Owned descendants/starttimes and exact rejected NVML owner retained; all owned contexts stopped'],
        'limits': {'gpus': [0], 'GPU6_excluded': True, 'CPU_threads': 8, 'host_GiB': 32,
            'added_VRAM_MiB': 30000, 'inner_wall_seconds': 80, 'outer_wall_seconds': 90},
        'decision': 'Capture completion is diagnostic only; no density, gradient, training quality or GRPO admission promotion',
        'reference_hashes': {str(p): sources[str(p)] for p in paths if p.suffix in ('.safetensors', '.json')}}
    plan_path = HERE / 'e2b-decode-body-plan-v1.json'; write(plan_path, plan); sources[str(plan_path)] = sha(plan_path)
    packet = {'schema': 'e2b_cached_decode_packet_v1', 'original_packet': original,
        'source_sha256': sources, 'actor_overrides': overrides, 'request': request,
        'expected_generated_ids': generated,
        'prompt_ids_sha256': hashlib.sha256(json.dumps(request['prompt'], separators=(',', ':')).encode()).hexdigest(),
        'native_scores': row['native_teacher_forced_logprobs'],
        'original_decoded_scores': row['actor_raw_logprobs'], 'common_resident_head_sha256': native_body['head_weight_sha256'],
        'retained_native_arrays': str(body_job / 'worker/native-body.safetensors'),
        'retained_prefill_arrays': str(body_job / 'worker/actor-body.safetensors'),
        'plan': str(plan_path)}
    packet_path = HERE / 'e2b_decode_body_v1_packet.json'; write(packet_path, packet)
    manifest = {'label': 'e2b_actual_actor_cached_decode_body_v1', 'kind': 'diagnostic', 'gpus': [0],
        'cpu_threads': 8, 'worker_threads': 4, 'max_ram_gib': 32, 'max_gpu_memory_mib': {'0': 30000},
        'timeout_seconds': 90, 'command': [str(ROOT / 'benchmarks/.venv/bin/python'),
            str(HERE / 'e2b_decode_body_trace_v1.py'), '--packet', str(packet_path), '--output', '{output}'],
        'source_sha256': {**sources, str(packet_path): sha(packet_path)},
        'decision': 'One base32 same-ID cached decode predictor121 body/head localization versus retained native/prefill; strict evidence-first owners; no native GPU2 reload, density limits unchanged, no training.'}
    validate(manifest)
    manifest_path = HERE / 'e2b_decode_body_v1_manifest.json'; write(manifest_path, manifest)
    write(HERE / 'e2b_decode_body_v1_preparation.json', {'status': 'QUEUE_READY_ROOT_REVIEW_REQUIRED',
        'manifest': str(manifest_path), 'manifest_sha256': sha(manifest_path), 'packet_sha256': sha(packet_path),
        'source_pins': len(manifest['source_sha256']), 'CPU_receipt': str(cpu / 'receipt.json'),
        'prior_native_reference_reused': True, 'GPU_jobs_launched': 0, 'new_runtime_or_admission_claim': False})
    print(json.dumps({'manifest': str(manifest_path), 'source_pins': len(manifest['source_sha256']), 'tests': result.returncode}))


if __name__ == '__main__': main()
