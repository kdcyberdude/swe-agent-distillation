"""Small post-run inventory and held original epoch1 CPU routes; no dispatch."""
import argparse
import hashlib
import json
import os
import re
import resource
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'grpo31-TRAIN7-independent-epoch1-resume-20261008'
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_TRAIN7_fastapi13786_epoch1_resume_20261008_v2'
PINS = {
    'admitted-plan-v3.json': 'cfa092a25dfdbabcb64bf703d139e01219f2eff294f668d58b525891a380ee59',
    'manifest-v2.json': 'e6a6a6a8ff28be9118821c83160a0f41df5fef9fcae48669d4a513c92d4b195c',
    'root-source-admission-v1.json': '298d8b1f5a246083c00218abbb5011e7d7e760a5e40fd6d0a56705e24905ed95',
    'CPU-audit-root-binding-preparation-v1.json': '4a891f3c04a7955848c1775eca7034b98b3751adea9a8b626a402befdd433eb3',
    'CPU-audit-manifest-preparation-v1.json': 'd38155caaba5b45c487f842545cfabee4684dd019f66a6e48d8b201e82005e31',
}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def link(path):
    return {'path': str(path), 'sha256': sha(path)}


def scalar(text, key, indent):
    matches = re.findall(r'^' + ' ' * indent + r'"' + re.escape(key) + r'": (.*?)(?:,)?$', text, re.M)
    if len(matches) != 1:
        raise ValueError('Exactly one bounded metadata field required: ' + key)
    return json.loads(matches[0])


def prepare():
    began = time.monotonic()
    if list(os.sched_getaffinity(0)) != [45]:
        raise ValueError('Only the parent allocated source-preparation CPU45')
    bindings = {}
    for suffix, expected in PINS.items():
        bindings[suffix] = link(HERE / (PREFIX + '-' + suffix))
        if bindings[suffix]['sha256'] != expected:
            raise ValueError('Frozen prospective binding changed: ' + suffix)
    manifest = json.loads(Path(bindings['manifest-v2.json']['path']).read_text())
    launch = json.loads((JOB / 'launch.json').read_text())
    receipt = json.loads((JOB / 'receipt.json').read_text())
    if not (receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt['timed_out']
            and launch['job_sha256'] == PINS['manifest-v2.json']
            and launch['command'] == receipt['command'] == [
                str(JOB / 'worker') if token == '{output}' else token for token in manifest['command']]
            and launch['gpus'] == receipt['gpus'] == manifest['gpus'] == [2, 3, 4, 5]
            and launch['source_sha256'] == manifest['source_sha256']
            and len(launch['source_sha256']) == 473
            and manifest['default_off'] is True and manifest['dispatch_admitted'] is False
            and manifest['dispatch_allowed'] is True and manifest['root_authorized_once'] is True):
        raise ValueError('Exact closed original epoch1 queue route required')
    phase_path = JOB / 'worker/result.json'
    handoff_path = JOB / 'worker/attempt1-completed-handoff.json'
    with phase_path.open('rb') as stream:
        phase_prefix = stream.read(192 * 1024).decode()
        stream.seek(-8192, os.SEEK_END)
        phase_tail = stream.read().decode()
    with handoff_path.open('rb') as stream:
        handoff_prefix = stream.read(16 * 1024).decode()
    if not (scalar(phase_prefix, 'completed', 2) is True
            and scalar(phase_prefix, 'error', 2) is None
            and scalar(phase_prefix, 'attempt_index', 6) == 1
            and scalar(handoff_prefix, 'attempt_index', 2) == 1
            and scalar(handoff_prefix, 'seed', 2) == 2026092901
            and scalar(phase_tail, 'next_attempt_index', 4) == 2
            and scalar(phase_tail, 'no_attempt_started', 4) is True
            and scalar(phase_tail, 'reward_created', 4) is False):
        raise ValueError('Only the genuine next completed prefix metadata')
    calls = scalar(handoff_prefix, 'all_agent_calls', 4)
    if calls != 60:
        raise ValueError('Actual raw call inventory changed; prepare new bounded routes')
    audit = HERE / (PREFIX + '-readout-audit-result-v1.json')
    routes = []
    for start in range(0, calls, 8):
        stem = PREFIX + '-readout-chunk-attempt1-calls' + str(start)
        routes.append({'attempt_index': 1, 'call_start': start, 'call_count': min(8, calls - start),
            'actual_plan_path': str(HERE / (stem + '-admitted-plan-v5.json')),
            'actual_output_path': str(HERE / (stem + '-result-v1.json')),
            'observer_audit': {'path': str(audit), 'sha256': None},
            'dispatch_admitted': False, 'source_closure_binding_pending_actual_audit': True})
    result = {
        'schema': 'grpo31_TRAIN7_epoch1_postrun_held_closure_preparation_v1',
        'status': 'ACTUAL_CLOSED0_ROUTE_AND_BOUNDED_METADATA_ONLY',
        'default_off': True, 'dispatch_admitted': False,
        'bindings': bindings, 'GPU_launch': link(JOB / 'launch.json'),
        'GPU_receipt': link(JOB / 'receipt.json'),
        'GPU_receipt_fields': {key: receipt[key] for key in ('finished_utc', 'exit_code', 'timed_out', 'wall_seconds', 'gpus')},
        'GPU_lease_route': {key: launch[key] for key in ('started_utc', 'pid', 'cores', 'gpus', 'uuids', 'job_sha256', 'boot_id')},
        'source_count': 473, 'source_hash_revalidation_performed': False,
        'phase_result': {'path': str(phase_path), 'bytes': phase_path.stat().st_size, 'sha256': None},
        'completed_handoff': {'path': str(handoff_path), 'bytes': handoff_path.stat().st_size, 'sha256': None},
        'payload_metadata_read_bytes': 192 * 1024 + 8192 + 16 * 1024,
        'full_payload_hash_reads': 0, 'full_payload_JSON_loads': 0,
        'raw_metadata_not_strict_audit': {'attempt_index': 1, 'seed': 2026092901,
            'calls': calls, 'actions': scalar(handoff_prefix, 'all_agent_actions', 4),
            'reward': scalar(handoff_prefix, 'reward', 4),
            'compactions': scalar(handoff_prefix, 'actual_compactions', 4),
            'pending_indices': [2, 3, 4, 5],
            'stop_reason': scalar(phase_tail, 'reason', 4)},
        'audit_then_chunks_then_join_then_typed_prefix': True,
        'CPU_dispatch_requires_root_authorization_after_six_update_SFT_pair': True,
        'audit_actual_plan_path': str(HERE / (PREFIX + '-readout-audit-admitted-plan-v5.json')),
        'audit_actual_output_path': str(audit),
        'chunk_preparation': link(HERE / (PREFIX + '-readout-chunk-preparation-v4.json')),
        'chunk_routes': routes,
        'join_preparation': link(HERE / (PREFIX + '-readout-join-preparation-v4.json')),
        'join_actual_plan_path': str(HERE / (PREFIX + '-readout-join-attempt1-admitted-plan-v5.json')),
        'join_actual_output_path': str(HERE / (PREFIX + '-readout-join-attempt1-result-v1.json')),
        'typed_prefix_worker': link(HERE / 'grpo31_TRAIN7_typed_prefix2_resume_20261008.py'),
        'typed_prefix_requires_both_actual_current_joins': True,
        'typed_prefix_completed_if_all_original_gates_pass': 2,
        'typed_prefix_pending_if_all_original_gates_pass': 4,
        'planned_group_denominator': 6, 'records_before_complete_K6': None,
        'optimizer_admission': False, 'K6_admission': False, 'quality_admission': False,
        'source_preparation_worker': link(Path(__file__).resolve()),
        'CPU_resources': {'affinity': sorted(os.sched_getaffinity(0)), 'math_threads': 1,
            'wall_seconds': time.monotonic() - began,
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            'address_space_limit_bytes': resource.getrlimit(resource.RLIMIT_AS)[0],
            'GPU_HTTP_framework_calls': 0},
    }
    output = HERE / (PREFIX + '-postrun-closure-preparation-v1.json')
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    return link(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    print(json.dumps(prepare()) if args.prepare else 'DEFAULT_OFF')
