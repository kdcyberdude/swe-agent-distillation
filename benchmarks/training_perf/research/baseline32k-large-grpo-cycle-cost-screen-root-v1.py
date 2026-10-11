"""Bind earned K6 inputs, then separately admit the bounded cost diagnostic."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import shutil
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'baseline32k-large-grpo-cycle-cost-screen-'


def read(path):
    return json.loads(Path(path).read_text())


def link(path):
    path = Path(path).resolve()
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(path=str(path), sha256=digest)


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return link(path)


def checked(descriptor):
    assert set(descriptor) == {'path', 'sha256'}
    assert link(descriptor['path']) == descriptor
    return read(descriptor['path'])


def prepare(directory):
    proof_path = directory / 'prepared_provenance.json'
    proof = read(proof_path)
    assert proof['kind'] == 'resum_grpo_training_preparation_v1'
    assert proof['learner_compatible'] and proof['bound_source_graph_verified_once']
    assert proof['all_six_original_attempts_still_denominator']
    group = checked(proof['complete_group_binding'])
    review = checked(proof['group_source_admission'])
    assert review['source_review_passed'] and review['root_authorized_once']
    assert group['completed_attempts'] == group['planned_rollouts'] == 6
    assert group['pending_attempts'] == 0 and not group['synthetic']
    assert group['instance_id'] == 'requests_7505' and group['partition'] == 'train'
    assert not group['validation_only'] and group['policy_version'] == 'base'
    assert [row['seed'] for row in group['episodes']] == list(range(2026092900, 2026092906))
    assert [row['reward'] for row in group['episodes']] == [1, 0, 0, 0, 0, 1]
    assert group['total_raw_agent_calls'] == 128 and group['total_raw_agent_actions'] == 93395
    rollouts = link(directory / 'prepared_rollouts.json')
    assert proof['output_sha256'] == rollouts['sha256']
    assert proof['source_model_sha256'] == group['base_checkpoint_sha256']
    template = HERE / (PREFIX + 'PREP-TEMPLATE-v1.json')
    plan = read(template)
    plan['original_update'].update(rollouts=rollouts['path'], provenance=str(proof_path),
        output=str(ROOT / 'benchmarks/results/training_perf/large-grpo-first-segment-diagnostic-v1'))
    plan['inputs'] = rollouts['path']
    plan['cost']['passive_observer_disk_reserve_bytes'] = 2 * 2**30
    plan.update(actual_closed_K6_inputs_present=True, dispatch_hold_reasons=[
        'Fresh source/resource root admission and exclusive all-six leases required.'])
    plan['source_sha256'].update(proof['direct_source_sha256'])
    paths = [Path(__file__), template, proof_path, Path(rollouts['path']),
        directory / 'native_BASE_epoch_CURRENT_reuse.json', directory / 'handoff_result.json']
    plan['source_sha256'].update({str(path): link(path)['sha256'] for path in paths})
    module = __import__('baseline32k-large-grpo-cycle-cost-screen-worker-v1')
    assert plan['operation'] == module.operation()
    assert plan['default_off'] and not plan['dispatch_allowed']
    return write(module.PREP, plan)


def admit():
    sys.path.insert(0, str(HERE.parent))
    from gpu_queue import LAB, sample
    owners = sample(LAB)
    assert not owners['active_lab_jobs']
    assert all(all(row['type'] == 'G' for row in owners['gpus'][i]['owners']) for i in range(6))
    queue = read(ROOT / 'benchmarks/results/training_perf/gpu_queue/status.json')
    assert not queue['running'] and not queue['pending'] and not queue['orphaned_jobs']
    module = __import__('baseline32k-large-grpo-cycle-cost-screen-worker-v1')
    plan = read(module.PREP)
    prior = read(HERE / 'baseline32k-large-grpo-capacity-review-v2.json')
    additional = prior['additional_source_sha256']
    sources = {**plan['source_sha256'], **additional, str(module.PREP): link(module.PREP)['sha256']}
    for path, digest in sources.items():
        assert link(path)['sha256'] == digest, 'Frozen source/input changed: ' + path
    full = checked(plan['checkpoint_identity']['actual_current_full_content_receipt'])
    stat = Path(full['model_path']).stat()
    assert full['status'] == 'pass' and full['stable_identity'] and full['original_full_hash_matches']
    assert full['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    assert dict(device=stat.st_dev, inode=stat.st_ino, size=stat.st_size,
        mtime_ns=stat.st_mtime_ns, ctime_ns=stat.st_ctime_ns) == full['after_stat']
    disk_free = shutil.disk_usage(ROOT).free
    reserve = plan['cost']['passive_observer_disk_reserve_bytes'] + plan['cost']['diagnostic_output_reserve_bytes']
    assert disk_free >= reserve + 8 * 2**30, 'Observer output reserve and8GiB disk headroom required'
    review = write(HERE / (PREFIX + 'root-review-v1.json'), dict(
        source_review_passed=True, root_authorized_once=True, blockers=[],
        checked_at_UTC=datetime.now(timezone.utc).isoformat(), additional_source_sha256=additional,
        reviewed_source_sha256=sources, current_owner_snapshot=owners,
        actual_closed_K6_input_proof=link(plan['original_update']['provenance']),
        actual_model_content=plan['checkpoint_identity']['actual_current_full_content_receipt'],
        resource_limit=dict(GPUs=list(range(6)), CPU_threads=26, RAM_GiB=168, queue_seconds=900),
        disk_reserve=dict(actual_free_bytes=disk_free, diagnostic_and_observer_bytes=reserve,
            retained_headroom_bytes=8 * 2**30),
        decision=plan['decision'], numerical_qualified=False, optimizer_steps=0, complete_cycles=0))
    admitted = dict(plan, default_off=False, dispatch_allowed=True,
        root_admission=dict(review=review, attempt_id=uuid.uuid4().hex, admitted=True))
    module.validate_plan(plan, admitted)
    write(module.AP, admitted)
    manifest = {key: admitted[key] for key in ('command', 'gpus', 'cpu_threads', 'worker_threads',
        'max_ram_gib', 'timeout_seconds', 'max_gpu_memory_mib', 'environment', 'kind',
        'diagnostic_timing', 'root_authorized_once', 'dispatch_allowed', 'decision')}
    manifest.update(label=admitted['job_label'], source_sha256=module.queue_sources(admitted))
    return write(HERE / (PREFIX + 'manifest-v1.json'), manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--prepare', type=Path)
    action.add_argument('--admit', action='store_true')
    args = parser.parse_args()
    if args.prepare is None and not args.admit:
        print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        assert os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
        signal.alarm(120)
        began = time.monotonic()
        result = prepare(args.prepare.resolve()) if args.prepare else admit()
        print(json.dumps(dict(output=result, wall_seconds=time.monotonic()-began,
            GPU_framework_calls=0, optimizer_steps=0, complete_cycles=0)))
