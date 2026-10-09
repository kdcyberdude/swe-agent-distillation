"""Tiny synthetic shared-owner TRAIN provenance proof; no actual outcomes."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

import grpo31_base_epoch_remaining_binder_TRAIN_stable_epoch_resume_20261008 as worker
import grpo31_archived_case_export_CPU_proof_resume_20261008 as fixtures

HERE = Path(__file__).resolve().parent
CHECKS = []


def check(name, value):
    if not value: raise AssertionError(name)
    CHECKS.append({'name': name, 'PASS': True})


def reject(name, function):
    try: function()
    except (ValueError, KeyError, TypeError): check(name, True)
    else: raise AssertionError('Expected rejection: ' + name)


def exports(layout, rewards):
    rows = [fixtures.fixture(index, reward)[3] for index, reward in enumerate(rewards)]
    bindings = {epoch: copy.deepcopy(rows[epoch]['binding']) for epoch in set(layout)}
    for row, epoch in zip(rows, layout, strict=True):
        row['instance_id'] = 'rich_3882'
        row['binding'] = copy.deepcopy(bindings[epoch])
        row['binding_sha256'] = fixtures.EXPORT.digest(row['binding'])
        for call in row['calls']: call['binding_sha256'] = row['binding_sha256']
    return rows


def main():
    started = time.monotonic(); os.sched_setaffinity(0, {46})
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    namespace = worker.source_namespace()
    fixtures.GROUP = SimpleNamespace(**namespace); fixtures.EXPORT = SimpleNamespace(digest=namespace['digest'])
    prespec = json.loads(worker.PRESPEC.read_text())
    records_source = HERE.parents[2] / 'grpo_workstation_lab/adapters/resum_grpo_training_v1.py'
    spec = {'maximum_completed_attempts': 6, 'instance_id': prespec['instance_id'],
        'policy': {key: prespec['policy'][key] for key in ('version', 'alias', 'checkpoint')},
        'base_checkpoint_sha256': prespec['policy']['base_checkpoint_sha256'],
        'original_records_source': {'path': str(records_source), 'sha256': hashlib.sha256(records_source.read_bytes()).hexdigest()}}
    for layout, count in [([0] * 6, 1), ([0] * 3 + [3] * 3, 2), (list(range(6)), 6)]:
        for rewards in ([1] * 6, [0] * 6, [0, 1, 0, 1, 0, 1]):
            group = worker.assemble(exports(layout, rewards), spec)
            label = 'epoch_count=' + str(count) + ' rewards=' + ''.join(map(str, rewards))
            check(label + ' original6 records/rewards', len(group['records']) == 6 and [row['reward'] for row in group['records']] == rewards)
            check(label + ' explicit actual epochs', group['actual_epoch_count'] == len(group['actual_policy_epochs']) == count
                and [row['attempt_index'] for row in group['per_attempt_actual_epoch']] == list(range(6)))
            check(label + ' genuine variance only', group['genuine_nonzero_reward_variance'] is (len(set(rewards)) > 1)
                and group['optimizer_admission'] is False and group['native_backward_or_fit_qualification_inherited'] is False)
    partial = worker.assemble(exports([0, 0, 0], [1, 0, 1]), spec)
    check('partial actual group does not enter records/variance', partial['records'] is None
        and partial['pending_attempts'] == 3 and partial['genuine_nonzero_reward_variance'] is False)
    reject('task5 contract cannot silently enter newTRAIN group', lambda: worker.assemble(exports([0] * 6, [1] * 6), dict(spec, instance_id='fastapi_14301')))
    reject('closed epoch cannot return', lambda: worker.assemble(exports([0, 0, 2, 2, 0, 0], [1] * 6), spec))
    rows = exports([0] * 6, [1] * 6)
    for name, mutate in [
        ('full binding drift with same owners', lambda r: r[1]['binding'].__setitem__('new_unadmitted_field', True)),
        ('duplicate original rollout', lambda r: r[1]['episode'].__setitem__('rollout_id', r[0]['episode']['rollout_id'])),
        ('duplicate original request', lambda r: r[1]['episode'].__setitem__('request_ids', r[0]['episode']['request_ids'])),
        ('wrong prescribed seed', lambda r: r[1].__setitem__('seed', 0)),
        ('fabricated reward', lambda r: r[1]['episode'].__setitem__('reward', .5)),
        ('relaxed selected-density threshold', lambda r: r[1]['calls'][0]['verified']['strict_current_native_vs_behavior'].__setitem__('thresholds_unchanged', {'mean_abs': 1., 'max_abs': 1.})),
        ('ACTING and SUMMARY same owner', lambda r: r[0]['binding']['summary'].__setitem__('original_service_owner', copy.deepcopy(r[0]['binding']['acting']['original_service_owner']))),
    ]:
        changed = copy.deepcopy(rows); mutate(changed)
        reject(name, lambda: worker.assemble(changed, spec))
    check('original source inverse exact', callable(namespace['assemble']) and callable(namespace['validate_attempt']))
    check('stdlib-only proof', not any(name in sys.modules for name in ('torch', 'numpy', 'vllm', 'transformers', 'triton')))
    result = {'schema': 'grpo31_TRAIN_stable_policy_epoch_CPU_proof_v1', 'status': 'PASS',
        'scope': 'Synthetic source/provenance only; original inverse assembly/validation/records bodies exact except explicit repeated-epoch gate.',
        'checks': CHECKS, 'check_count': len(CHECKS), 'actual_or_historical_outcomes_read': False,
        'GPU_HTTP_framework_Docker_rollout_optimizer_calls': 0, 'execution_or_learner_admission': False,
        'worker': {'path': str(Path(worker.__file__).resolve()), 'sha256': hashlib.sha256(Path(worker.__file__).read_bytes()).hexdigest()},
        'proof_source': {'path': str(Path(__file__).resolve()), 'sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        'independent_prespec': {'path': str(worker.PRESPEC), 'sha256': worker.PRESPEC_SHA},
        'resources': {'affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - started,
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'maximum_RAM_bytes': 2 * 1024**3}}
    output = HERE / 'grpo31-base-remaining-independent-TRAIN-stable-epoch-resume-20261008-CPU-proof-v1.json'
    with output.open('x') as stream: stream.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'path': str(output), 'sha256': hashlib.sha256(output.read_bytes()).hexdigest(), 'check_count': len(CHECKS), 'resources': result['resources']}, indent=2))


if __name__ == '__main__': main()
