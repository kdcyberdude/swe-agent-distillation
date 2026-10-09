"""Create-only CPU gates and root-scheduled fixed body/head trace recipe."""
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
    original = json.loads((HERE / 'e2b_actor_density_v5_packet.json').read_text())
    job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_actor_native_density_v5'
    source_result = json.loads((job / 'worker/density-diagnostic.json').read_text())
    assert source_result['status'] == 'density_pilot_rejected'
    case = json.loads((job / 'worker/actual-cases.json').read_text())[0]
    row = source_result['native']['rows'][0]
    assert case['mode'] == 'base' and case['case'] == 'ordinary_tool' and len(case['segment']['input_ids']) == 123
    assert row['actor_prompt_vs_native']['max_abs_logprob_error'] > .10
    echo = json.loads((job / 'worker/base-ordinary_tool-prompt.json').read_text())['request']
    assert echo['prompt'] == case['segment']['input_ids']
    echo = {**echo, 'max_tokens': 0, 'request_id': 'e2b-body-trace-v3-fixed'}
    new = ['e2b_actor_body_witness_v3.py', 'e2b_actor_body_trace_v3.py',
           'test_e2b_actor_body_trace_v3.py', 'prepare_e2b_actor_body_trace_v3.py']
    for name in new: ast.parse((HERE / name).read_text())
    receipt_dir = HERE / 'e2b-actor-body-trace-cpu-v3'; receipt_dir.mkdir()
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1',
        'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'PYTHONPATH': str(HERE)}
    command = [str(ROOT / 'benchmarks/.venv/bin/python'), '-m', 'unittest', '-v', 'test_e2b_actor_body_trace_v3']
    run = subprocess.run(command, env=env, text=True, capture_output=True, timeout=120)
    receipt = {'status': 'PASS' if run.returncode == 0 else 'FAIL', 'tests': 8, 'command': command,
        'exit_code': run.returncode, 'stdout': run.stdout, 'stderr': run.stderr,
        'cpu_affinity': sorted(os.sched_getaffinity(0)), 'peak_child_RSS_bytes': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024,
        'wall_seconds': time.monotonic() - started, 'GPU_execution': False, 'full_model_loaded': False}
    write(receipt_dir / 'receipt.json', receipt)
    assert run.returncode == 0 and receipt['peak_child_RSS_bytes'] <= 2 * 1024 ** 3
    selected = ('e2b_actor_density_v1.py', 'gpu_queue.py', 'run.py', 'e2b_serving_entry_v1.py',
        'e2b_grpo_native_v2.py', 'e2b_grpo_native_v3.py', 'e2b_fp32_head_autograd_v1.py',
        'e2b_stable_selected_logprob_v1.py', 'resum_training.py', 'qat_bf16_softcap_logprobs_v1.py',
        'config.json', 'tokenizer_config.json', 'tokenizer.json', 'modeling_gemma4.py',
        'gemma4.py', 'gemma4_mm.py', 'logits_processor.py', 'gpu_model_runner.py', 'gpu_input_batch.py',
        'gpu_worker.py', 'input_processor.py', 'vllm.py', 'envs.py', 'api_router.py')
    sources = {path: digest for path, digest in original['source_sha256'].items() if Path(path).name in selected}
    paths = [HERE / name for name in new] + [job / 'job.json', job / 'receipt.json',
        job / 'worker/density-diagnostic.json', job / 'worker/native.json', job / 'worker/actual-cases.json',
        job / 'worker/base-ordinary_tool-prompt.json', receipt_dir / 'receipt.json',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/layernorm.py',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/completion/protocol.py',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/completion/serving.py',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/torch/version.py',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/config/model.py',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/models/utils.py',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/transformers/configuration_utils.py',
        ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_actor_body_head_trace_v1/job.json',
        ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_actor_body_head_trace_v1/receipt.json',
        ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_actor_body_head_trace_v1/body-head-failure-readout-v1.json',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/compilation/decorators.py',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/config/cache.py',
        ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_actor_body_head_trace_v2/job.json',
        ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_actor_body_head_trace_v2/receipt.json',
        ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_actor_body_head_trace_v2/worker/actor-realized-head-before-guard.json',
        ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_actor_body_head_trace_v2/body-head-failure-readout-v2.json']
    sources.update({str(path): sha(path) for path in paths})
    assert all(sha(path) == digest for path, digest in sources.items())
    packet = {'kind': 'e2b_actual_fixed_echo_body_trace_packet_v3', 'actor': original['actor'],
        'gpus': [0, 2], 'server_cores': list(range(8)), 'learner_cores': list(range(8, 12)),
        'thresholds': {'mean_abs_logprob_error': .02, 'max_abs_logprob_error': .10},
        'actor_overrides': ['--enforce-eager', '--no-async-scheduling', '--worker-extension-cls',
            'e2b_actor_body_witness_v3.BodyWitness', '--hf-overrides', '{"head_dtype":"float32","text_config":{"head_dtype":"float32"}}'],
        'actor_extra_environment': original['actor_extra_environment'], 'fixed_case': case,
        'fixed_echo_request': echo, 'fixed_native_score': row['actor_prompt_vs_native']['native_teacher_forced_logprobs'][31],
        'original_actor_echo_score': row['actor_prompt_vs_native']['actor_raw_logprobs'][31],
        'source_sha256': sources, 'head_only_same_input_abs_logprob_gate': .005,
        'scope': 'Only fixed123-ID actor echo0 plus same native body/head. Installed echo0 internally computes one discarded step; no fresh GRPO action, reward, adapter reload, optimizer or quality evaluation.'}
    packet_path = HERE / 'e2b_actor_body_trace_v3_packet.json'; write(packet_path, packet)
    manifest = {'label': 'e2b_actual_actor_body_head_trace_v3', 'kind': 'diagnostic', 'gpus': [0, 2],
        'cpu_threads': 12, 'worker_threads': 4, 'max_ram_gib': 48,
        'max_gpu_memory_mib': {'0': 30000, '2': 22528}, 'timeout_seconds': 120,
        'command': [str(ROOT / 'benchmarks/.venv/bin/python'), str(HERE / 'e2b_actor_body_trace_v3.py'),
            '--packet', str(packet_path), '--output', '{output}'],
        'source_sha256': {**sources, str(packet_path): sha(packet_path)},
        'decision': 'Fixed actual123-ID V5 echo; verify actual FP32 head+full resident headW SHA, rescore SAME actor hidden through default/strict native head, compare35 body boundaries and layer0norm. Body flags unchanged; preserve V5 .02/.10 rejection and earned sampler/resident evidence.'}
    assert not (ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / manifest['label']).exists()
    validate(manifest); manifest_path = HERE / 'e2b_actor_body_trace_v3_manifest.json'; write(manifest_path, manifest)
    snapshots = receipt_dir / 'sources'; snapshots.mkdir()
    for name in new:
        path = HERE / name
        with (snapshots / sha(path)).open('xb') as stream: stream.write(path.read_bytes())
    write(HERE / 'e2b_actor_body_trace_v3_preparation.json', {'status': 'QUEUE_READY_ROOT_REVIEW',
        'manifest': str(manifest_path), 'manifest_sha256': sha(manifest_path), 'packet_sha256': sha(packet_path),
        'CPU_receipt': str(receipt_dir / 'receipt.json'), 'CPU_receipt_sha256': sha(receipt_dir / 'receipt.json'),
        'worker_sha256': sha(HERE / new[1]), 'extension_sha256': sha(HERE / new[0]),
        'tests_passed': 8, 'elapsed_seconds': time.monotonic() - started, 'GPU_launched': False,
        'runtime_or_quality_claim': False, 'original_density_gate_changed': False})
    print(json.dumps({'status': 'queue_ready', 'manifest': str(manifest_path), 'tests': 8}))


if __name__ == '__main__': main()
