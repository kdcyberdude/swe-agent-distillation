"""Create-only one-operator attention plan, CPU gates and root queue recipe."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
from gpu_queue import validate


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, value):
    with path.open('x') as stream: json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')


def main():
    os.sched_setaffinity(0, [36, 37]); began = time.monotonic()
    previous = json.loads((HERE / 'e2b_decode_body_v1_packet.json').read_text())
    original = previous['original_packet']; sources = dict(previous['source_sha256'])
    files = ['e2b_layer0_attention_inputs_v1.py', 'e2b_layer0_attention_trace_v1.py',
        'test_e2b_layer0_attention_v1.py', 'prepare_e2b_layer0_attention_v1.py', 'analyze_e2b_layer0_attention_v1.py']
    for name in files: ast.parse((HERE / name).read_text())
    cpu = HERE / 'e2b-layer0-attention-inputs-v1-cpu'; cpu.mkdir()
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1',
        'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'PYTHONPATH': str(HERE)}
    command = [str(ROOT / 'benchmarks/.venv/bin/python'), '-m', 'unittest', '-v', 'test_e2b_layer0_attention_v1']
    result = subprocess.run(command, env=env, text=True, capture_output=True, timeout=120)
    receipt = {'status': 'PASS' if result.returncode == 0 else 'FAIL', 'tests': 3, 'command': command,
        'exit_code': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr,
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
        'peak_child_RSS_bytes': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024,
        'GPU_execution': False, 'full_model_loaded': False, 'runtime_qualification': False}
    write(cpu / 'receipt.json', receipt)
    assert result.returncode == 0 and receipt['peak_child_RSS_bytes'] <= 2 * 2**30
    package = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages'
    job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_actor_cached_decode_body_v1'
    sources.update({str(path): sha(path) for path in [*(HERE / name for name in files), cpu / 'receipt.json',
        HERE / 'e2b-layer0-body-next-decision-v1.json', HERE.parent / 'contraction_accuracy_probe.py',
        HERE.parent / 'contraction_probe.py', package / 'vllm/v1/attention/backends/triton_attn.py',
        package / 'vllm/v1/attention/ops/triton_unified_attention.py', package / 'vllm/v1/attention/ops/triton_attention_helpers.py',
        package / 'vllm/model_executor/layers/attention/attention.py', package / 'vllm/model_executor/layers/rotary_embedding/base.py',
        package / 'vllm/model_executor/layers/rotary_embedding/common.py', package / 'vllm/model_executor/layers/activation.py',
        package / 'vllm/_version.py', job / 'receipt.json', job / 'cached-decode-readout-v1.json']})
    plan = {'schema': 'e2b_layer0_attention_inputs_plan_v1', 'prepared_before_assessment': True,
        'operation': 'Actual cached layer0 attention query121, post-RoPE before o_proj',
        'same_inputs': {'Q16': [1, 8, 256], 'actual_cache_K16_and_V16': [122, 1, 256],
            'scale': 1., 'causal_valid_keys': list(range(122)), 'sliding_window': 512, 'attention_softcap': None,
            'GQA': '8query:1KV', 'KVdtype': 'unquantized BF16', 'k_eq_v': False, 'KVsharing_layer0': False},
        'gate_before_numeric_assessment': ['Exact original91prompt+32returnedIDs/seed/source/terminal',
            'Actual TP1 TritonAttentionImpl route and live Q/K/V/output/cache layouts/metadata',
            'Latest logical cache121K/V bytes equal actual currentK/V after source-ordered cache update',
            'Native eager on copied SAME BF16 Q/cacheK/V at quiet RPC after natural completion',
            'Realized FP32 head/full resident headSHA and strict evidence-first owner bounds unchanged'],
        'references': {'ideal': 'FP64 exact promotion of BF16 post-RoPE Q/K/V, scale1 softmax(QK.T)V',
            'native_boundaries': 'RNEBF16(FP64 QK.T); FP64softmax then RNEBF16P; FP64 P16V16',
            'separation': 'Ideal accuracy and native deliberate-BF16-boundary implementation fidelity are graded separately'},
        'numerical_budgets_prespecified': {'elementwise': '1.5BF16 ULP(reference)+1e-6 assessed-reference RMS',
            'per_head_query_RMSE': '.0045 reference-row RMS+1e-6 assessed-reference RMS',
            'native_and_actor_independently_against_ideal': True, 'native_also_against_its_BF16_boundaries': True,
            'raw_unequal_counts': 'DIAGNOSTIC_ONLY', 'report': 'All2048entries, percentiles/nearzero/cancellation/outliers/BF16roundingfloor'},
        'FP64_validation': 'CPU fsum8 chosen AVcoordinates vs FP64 dot: ≤32eps64 sumAbsProducts; represented operands/proof saved',
        'density_mean_max_unchanged': [.02, .10], 'public_GRPO_objective_or_masks_changed': False,
        'coverage': 'Only one actual layer0 forward row; no all35 recapture, full native model, backward, reward/update/quality/admission',
        'timings': 'Profiler route is diagnostic; no inference/training speed claim',
        'limits': {'gpus': [0], 'GPU6_excluded': True, 'CPU_threads': 8, 'host_GiB': 32,
            'added_VRAM_MiB': 30000, 'inner_seconds': 80, 'outer_seconds': 90},
        'decision': 'Preserve any numerical failure. If BF16score boundary dominates native ideal error, propose one explicit learner attention arithmetic candidate with independent identical-incoming-gradient backward before density integration. No automatic wholemodel promotion.'}
    plan_path = HERE / 'e2b-layer0-attention-inputs-v1-plan.json'; write(plan_path, plan); sources[str(plan_path)] = sha(plan_path)
    packet = {**previous, 'schema': 'e2b_actual_layer0_attention_inputs_packet_v1', 'source_sha256': sources,
        'request': {**previous['request'], 'request_id': 'e2b-layer0-attention-v1-base-ordinary_tool'}, 'plan': str(plan_path)}
    packet['actor_overrides'] = list(previous['actor_overrides'])
    packet['actor_overrides'][packet['actor_overrides'].index('--worker-extension-cls') + 1] = 'e2b_layer0_attention_inputs_v1.AttentionWitness'
    packet_path = HERE / 'e2b-layer0-attention-inputs-v1-packet.json'; write(packet_path, packet)
    manifest = {'label': 'e2b_actual_layer0_attention_inputs_v1', 'kind': 'diagnostic', 'gpus': [0],
        'cpu_threads': 8, 'worker_threads': 4, 'max_ram_gib': 32, 'max_gpu_memory_mib': {'0': 30000},
        'timeout_seconds': 90, 'command': [str(ROOT / 'benchmarks/.venv/bin/python'),
            str(HERE / 'e2b_layer0_attention_trace_v1.py'), '--packet', str(packet_path), '--output', '{output}'],
        'source_sha256': {**sources, str(packet_path): sha(packet_path)},
        'decision': 'One actual layer0cached attention121 Q/cacheKV/pre-o_proj output plus quiet same-input native eager; CPU FP64 ideal+BF16-boundary gates; original32IDs/density/GRPO objective unchanged; no native model/all35 replay.'}
    validate(manifest); manifest_path = HERE / 'e2b-layer0-attention-inputs-v1-manifest.json'; write(manifest_path, manifest)
    write(HERE / 'e2b-layer0-attention-inputs-v1-preparation.json', {'status': 'QUEUE_READY_ROOT_REVIEW',
        'manifest': str(manifest_path), 'manifest_sha256': sha(manifest_path), 'packet_sha256': sha(packet_path),
        'source_pins': len(manifest['source_sha256']), 'CPU_receipt': str(cpu / 'receipt.json'),
        'GPU_jobs_launched': 0, 'new_accuracy_quality_or_admission_claim': False})
    print(json.dumps({'manifest': str(manifest_path), 'source_pins': len(manifest['source_sha256']), 'tests': result.returncode}))


if __name__ == '__main__': main()
