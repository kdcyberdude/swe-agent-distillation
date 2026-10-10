"""Close the retained registered-op screen; no framework or device access."""
import hashlib
import json
import os
import resource
import statistics
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESEARCH = ROOT / 'benchmarks/training_perf/research'
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_grpo_lora_expand_registered_Punica_graph_SM120_resume_20261011_gpu0_v1'
PREFIX = 'e2b-grpo-inference-root-registered-resume-20261011-'
resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
read_bytes = 0


def read(path):
    global read_bytes
    assert path.stat().st_size <= 2 << 20
    data = path.read_bytes()
    read_bytes += len(data)
    assert read_bytes <= 4 << 20
    return data


def ref(path):
    data = read(path)
    return {'path': str(path), 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


worker_ref = ref(JOB / 'worker.json')
worker = json.loads(read(JOB / 'worker.json'))
receipt = json.loads(read(JOB / 'receipt.json'))
launch = json.loads(read(JOB / 'launch.json'))
plan = json.loads(read(RESEARCH / (PREFIX + 'admitted-v1.json')))
assert receipt['exit_code'] == 0 and not receipt['timed_out'] and worker['passed']
assert worker['plan_sha256'] == ref(RESEARCH / (PREFIX + 'admitted-v1.json'))['sha256']
assert worker['source_sha256'] == plan['source_sha256']
assert launch['gpus'] == receipt['gpus'] == [0]
assert launch['uuids'] == [worker['GPU_UUID']]
assert worker['actual_installed_Punica_add_expand_body']
assert worker['Library_retained_until_process_exit']
assert worker['complete_graph_output_checks'] and worker['stable_pointer_checks']
assert worker['registered_dispatch_counts'] == {'eligible_calls': 654, 'native_fallback_calls': 0}
for name in ('actor_loaded', 'model_loaded', 'learner_invoked', 'sampling_modified',
             'full_Punica_constructor_exercised', 'fullcycle_qualified',
             'quality_qualified', 'performance_qualified'):
    assert worker[name] is False
cases = []
assert len(worker['cases']) == 6
for case in worker['cases']:
    assert len(case['trials']) == 12 and case['native_candidate_unequal'] == 0
    assert case['native_candidate_max_abs'] == 0
    assert all(err == {'max_abs': 0.0, 'rms_abs': 0.0, 'outliers': 0} for err in case['errors'].values())
    native, candidate = [], []
    for trial in case['trials']:
        assert trial['original_adds_per_graph_replay'] == 100
        n = trial['native_milliseconds_per_original_add_including_reset']
        c = trial['candidate_milliseconds_per_original_add_including_reset']
        assert n > 0 and c > 0
        native.append(n)
        candidate.append(c)
    cases.append({'widths': case['widths'], 'scratch_dtype': case['input_dtype'],
                  'native_median_us': statistics.median(native) * 1000,
                  'candidate_median_us': statistics.median(candidate) * 1000,
                  'median_paired_speedup': statistics.median(n / c for n, c in zip(native, candidate)),
                  'paired_trials': 12, 'candidate_faster_pairs': sum(n > c for n, c in zip(native, candidate)),
                  'native_candidate_bitwise_equal': True, 'reference_errors': case['errors'],
                  'raw_trial_source': worker_ref})
result = {
    'schema': 'e2b_lora_expand_SM120_actual_registered_component_readout_v1',
    'created_utc': datetime.now(timezone.utc).isoformat(), 'recipe': 'small_grpo',
    'passed': True, 'start_utc': launch['started_utc'], 'finish_utc': receipt['finished_utc'],
    'queue_wall_seconds': receipt['wall_seconds'], 'worker_wall_seconds': worker['wall_seconds'],
    'job': str(JOB), 'cases': cases,
    'hardware': {'GPU_UUID': worker['GPU_UUID'], 'model': worker['device_name'], 'capability': worker['capability'], 'physical_GPUs': [0]},
    'registered_operator': worker['registered_operator'], 'registered_schema': worker['registered_schema'],
    'registered_dispatch_counts': worker['registered_dispatch_counts'],
    'registered_counter_scope': worker['registered_counter_scope'],
    'performance_scope': worker['timing_scope'],
    'represented_input_scope': 'Deterministic synthetic operands shaped from retained production dimensions; not exported actor tensors',
    'current_native_shrink_scratch_dtype': 'FP32',
    'conditional_BF16_scratch_only': True,
    'qualification': {'operation_numerical': True, 'actual_actor_inputs': False, 'full_constructor': False, 'compiler_profile_actor': False, 'pilot_training_quality': False, 'broader_quality': False, 'complete_cycle': False, 'controlled_whole_actor_performance': False},
    'useful_MFU_pct': None, 'physical_bandwidth': None, 'energy_joules': None,
    'current_completecycle_inference_share_pct': None, 'no_qualified_completecycle_result_yet': True,
    'next_decision': 'Verify the private pre-capture installation in a bounded original small actor, including full constructor/compiler/profile, original request/adapter/sampler binding and actual represented inputs, before matched whole-actor timing.',
    'evidence': [ref(JOB / name) for name in ('launch.json', 'receipt.json', 'worker.json')] + [ref(RESEARCH / (PREFIX + name)) for name in ('admitted-v1.json', 'queue-v1.json', 'source-review-v2.json')],
    'CPU_readout_budget': {'CPU': 47, 'math_threads': 1, 'CUDA_VISIBLE_DEVICES': '', 'RSS_cap_bytes': 1 << 30, 'wall_cap_seconds': 30, 'metadata_cap_bytes': 4 << 20, 'tensor_model_trace_bytes': 0},
    'actual_read_bytes': read_bytes,
}
destination = RESEARCH / (PREFIX + 'readout-v1.json')
assert not destination.exists()
destination.write_text(json.dumps(result, sort_keys=True, indent=2) + '\n')
os.chmod(destination, 0o444)
print(json.dumps({'passed': True, 'output': str(destination), 'cases': [{k: c[k] for k in ('widths', 'scratch_dtype', 'median_paired_speedup')} for c in cases], 'actual_read_bytes': read_bytes}))
