"""Default-off typed actual task7 K6 binding; same initial policy, separate real epochs."""
import argparse
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

import e2b_next_TRAIN_summary_projection_pending4_resume_20261008 as worker
import e2b_next_TRAIN_summary_projection_pending4_readout_resume_20261008 as reader

HERE = Path(__file__).resolve().parent
require, sha = worker.require, worker.sha


def read(path):
    return json.loads(Path(path).read_text())


def pinned(link):
    require(Path(link['path']).is_absolute() and sha(link['path']) == link['sha256'], 'Immutable typed authority changed')
    return read(link['path'])


def earned():
    old, second, first = worker.validate_prefix()
    authorities = [{'path': str(worker.prior.PREFIX), 'sha256': worker.prior.PREFIX_SHA},
        {'path': str(worker.PREFIX), 'sha256': worker.PREFIX_SHA}]
    epochs = [{'epoch_id': link['sha256'], 'authority': link, 'actor_identity': report['actor_identity'],
        'closed_owned_cleanup_verified': True, 'summary_input_protocol':
        'untouched_no_summary_branch_identity' if index == 0 else worker.projection.CONTRACT}
        for index, (link, report) in enumerate(zip(authorities, (old, second)))]
    records = [{**report['records'][0], 'epoch_id': link['sha256']}
        for link, report in zip(authorities, (old, second))]
    return {'logical_cycle_id': first['cycle_id'], 'common_policy': old['common_policy'],
        'epochs': epochs, 'records': records}


def validate_typed(value):
    records, epochs = value['records'], value['epochs']
    by_epoch = {entry['epoch_id']: entry for entry in epochs}
    require(len(by_epoch) == len(epochs) and len({entry['actor_identity']['actor_worker_pid'] for entry in epochs}) == len(epochs),
        'Duplicate authority/actor epoch cannot be counted twice')
    require([row['attempt_index'] for row in records] == list(range(len(records))) and 2 <= len(records) <= 6,
        'Typed original earned prefix must contain each index once')
    for index, epoch in enumerate(epochs):
        require(epoch['epoch_id'] == epoch['authority']['sha256']
            and sha(epoch['authority']['path']) == epoch['epoch_id'] and epoch['closed_owned_cleanup_verified'] is True
            and worker.policy(epoch['actor_identity']) == value['common_policy']
            and epoch['summary_input_protocol'] == ('untouched_no_summary_branch_identity' if index == 0 else worker.projection.CONTRACT),
            'Epoch authority, actual cleanup, common policy or protocol differs')
    resets, rollouts, seeds = set(), set(), set()
    for index, entry in enumerate(records):
        require(entry['epoch_id'] in by_epoch and entry['actor_identity'] == by_epoch[entry['epoch_id']]['actor_identity'],
            'Actual record relabelled into another actor epoch')
        record = pinned(entry['record'])
        geometry = worker.geometry(record, index, entry['actor_identity'], value['logical_cycle_id'])
        require(all(entry[key] == expected for key, expected in geometry.items()), 'Typed reward, seed or geometry changed')
        require(geometry['reset_id'] not in resets and geometry['rollout_id'] not in rollouts and geometry['seed'] not in seeds,
            'Duplicate seed/reset/tool attempt cannot earn a second record')
        resets.add(geometry['reset_id']); rollouts.add(geometry['rollout_id']); seeds.add(geometry['seed'])
    return value


def combine(prefix, report, authority):
    require(report['task_id'] == worker.TASK and report['task_number'] == 7
        and report['summary_input_protocol'] == worker.projection.CONTRACT
        and report['earned_prefix'] == {'path': str(worker.PREFIX), 'sha256': worker.PREFIX_SHA}
        and report['common_policy'] == prefix['common_policy'] == worker.policy(report['actor_identity'])
        and report['old_task5_records_reused'] is False and report['all6_qualified'] is False
        and report['optimizer_updates'] is None and report['population_reward_variance'] is None
        and report['original_zero_variance_skip_required'] is False and report['genuine_variance_observed'] is False
        and report['learner8192_guard_unchanged'] is True and report['fresh_restore_verified'] is False
        and report['automatic_promotion'] is False and report['fullcycle_or_quality_or_controlled_performance_qualified'] is False
        and report['original_semantic_readout']['owned_cleanup_verified'] is True,
        'Only original qualified pending episodes with closed cleanup may enter typed binding')
    rows = report['records']
    indices = [row['attempt_index'] for row in rows]
    require(indices == worker.PENDING[:len(rows)] and report['completed_indices'] == indices
        and report['pending_indices'] == worker.PENDING[len(rows):]
        and report['actual_real_rewards'] == [row['reward'] for row in rows]
        and len(report['summary_coverage']) == len(rows), 'Actual pending rewards/coverage/prefix differ')
    complete = len(rows) == 4
    require(report['new_pending4_episodes_qualified'] is complete
        and report['status'] == ('NEW_PROTOCOL_PENDING4_REAL_EPISODES_CLOSED' if complete else 'NEW_PROTOCOL_PENDING4_FAILURE_RETAINED'),
        'Failure cannot be relabelled into completed pending collection')
    for row, coverage, observation in zip(rows, report['summary_coverage'], report['original_semantic_readout']['observations']):
        require(coverage['attempt_index'] == observation['attempt_index'] == row['attempt_index']
            and coverage['whole_projected_source_coverage_verified'] is True
            and coverage['original_all_raw_character_contract_requalified'] is False
            and observation['real_tool_grader_and_all_q_verified'] is True
            and observation['reward'] == row['reward'] and observation['calls'] == row['calls']
            and observation['action_tokens'] == row['actions'], 'Actual q/grader/visible coverage observation differs')
    require(len(report['original_semantic_readout']['observations']) == len(rows), 'A completed actual q observation was lost')
    value = {'logical_cycle_id': prefix['logical_cycle_id'], 'common_policy': prefix['common_policy'],
        'epochs': [*prefix['epochs'], *([{'epoch_id': authority['sha256'], 'authority': authority,
            'actor_identity': report['actor_identity'], 'closed_owned_cleanup_verified': True,
            'summary_input_protocol': worker.projection.CONTRACT}] if rows else [])],
        'records': [*prefix['records'], *[{**row, 'epoch_id': authority['sha256']} for row in rows]]}
    validate_typed(value)
    rewards = [row['reward'] for row in value['records']]
    mean = sum(rewards)/6 if complete else None
    variance = sum((reward-mean)**2 for reward in rewards)/6 if complete else None
    return {'schema': 'e2b_original_TRAIN7_projection_typed_K6_binding_v1',
        'status': 'SIX_REAL_ORIGINAL_TRAIN7_RECORDS_TYPED' if complete else 'PARTIAL_REAL_ORIGINAL_TRAIN7_PREFIX_TYPED',
        'task_number': 7, 'task_id': worker.TASK, **value,
        'completed_indices': list(range(len(value['records']))), 'pending_indices': list(range(len(value['records']), 6)),
        'actual_real_rewards': rewards, 'all6_actual_records_qualified': complete,
        'population_reward_mean': mean, 'population_reward_variance': variance,
        'original_zero_variance_skip_required': complete and variance == 0,
        'genuine_nonzero_variance_group_observed': complete and variance > 0,
        'actual_calls': sum(row['calls'] for row in value['records']),
        'actual_action_tokens': sum(row['actions'] for row in value['records']),
        'summary_input_protocol': worker.projection.CONTRACT,
        'pending_attempt_authority': authority,
        'original_raw_source_summary_failure_requalified': False, 'old_task5_records_reused': False,
        'learner8192_guard_unchanged': True, 'optimizer_admission': False, 'optimizer_updates': None,
        'learner_export_reload_restore_called': False, 'wholecycle_performance_qualified': False,
        'training_quality_qualified': False, 'automatic_promotion': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","GPU_HTTP_Docker_framework_calls":0}')
        return
    require(args.plan and args.output and not args.output.exists() and len(os.sched_getaffinity(0)) == 1,
        'Fresh bounded oneCPU root-admitted binding required')
    plan = read(args.plan)
    require(plan['schema'] == 'e2b_original_TRAIN7_projection_typed_K6_preparation_v1'
        and plan['default_off'] is False and plan['dispatch_admitted'] is True
        and plan['reader_sha256'] == sha(__file__), 'Explicit root typed binder admission required')
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Pinned typed binding source changed')
    require(plan['pending_readout']['path'] == plan['proposed_pending_readout']
        and plan['source_sha256'].get(plan['pending_readout']['path']) == plan['pending_readout']['sha256'],
        'Exact root earned pending readout must enter the pinned binding closure')
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Typed K6 binder110s')))
    signal.setitimer(signal.ITIMER_REAL, 110)
    report = pinned(plan['pending_readout'])
    operation = report['operation']
    actual_manifest = pinned(operation['manifest'])
    _, _, _, receipt = reader.prepared().admitted({'operation': operation, 'expected_job_label': actual_manifest['label']})
    require(receipt == report['GPU_receipt'], 'Actual independent readout receipt differs')
    result = combine(earned(), report, plan['pending_readout'])
    result.update(root_admitted_plan={'path': str(args.plan), 'sha256': sha(args.plan)},
        exact_original_archive_admission_rechecked=True,
        CPU={'wall_seconds': time.monotonic()-began, 'affinity': sorted(os.sched_getaffinity(0)),
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, 'GPU_HTTP_Docker_framework_calls': 0})
    require(result['CPU']['wall_seconds'] <= 110 and result['CPU']['peak_RSS_bytes'] <= 2*2**30 and 'torch' not in sys.modules,
        'Typed binder resource/no-framework contract exceeded')
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({key: result[key] for key in ('status', 'completed_indices', 'pending_indices', 'population_reward_variance', 'CPU')}))


if __name__ == '__main__':
    main()
