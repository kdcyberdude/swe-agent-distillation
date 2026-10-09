"""Earned TRAIN20 prefix retains its actual actor epoch; only2..5 are pending."""
import json
from pathlib import Path

from e2b_next_TRAIN20_group_resume_20261008_v2 import geometry, policy, require, sha, SEEDS, TASK

HERE = Path(__file__).resolve().parent
PREFIX = HERE/'e2b-next-TRAIN20-suffix-earned-prefix-resume-20261008-v1.json'
AUTHORITY = HERE/'e2b-next-TRAIN20-partial-readout-source-overlay-resume-20261008-result-v1.json'
AUTHORITY_SHA = '975ca8588c078ecc0721c4a41eeb5a7b7e9cf764b1f9f778f748dd6d7fc6c057'
PENDING = [2, 3, 4, 5]


def pinned(link):
    require(sha(link['path']) == link['sha256'], 'Earned prefix immutable link changed')
    return json.loads(Path(link['path']).read_text())


def validate_prefix(prefix, *, verify_records=True):
    report = pinned(prefix['authority'])
    require(prefix['authority'] == {'path': str(AUTHORITY), 'sha256': AUTHORITY_SHA}
        and report['schema'] == 'e2b_next_TRAIN_resident_K6_independent_readout_v1'
        and report['status'] == 'PARTIAL_NEW_TRAIN_GROUP_FAILURE_RETAINED'
        and report['task_number'] == 20 and report['task_id'] == TASK
        and report['completed_indices'] == [0, 1] and report['pending_indices'] == PENDING
        and report['all6_qualified'] is False and report['optimizer_updates'] is None
        and report['automatic_promotion'] is False
        and report['original_semantic_readout']['fresh_attempts_completed'] == 2
        and report['original_semantic_readout']['owned_cleanup_verified'] is True
        and all(r['real_tool_grader_and_all_q_verified'] is True for r in report['original_semantic_readout']['observations']),
        'Exactly the independently earned closed0/1 prefix is required')
    receipt, launch, queued, admitted = [pinned(prefix['CPU_authority'][key]) for key in ('receipt', 'launch', 'manifest', 'admitted_plan')]
    require(receipt['label'] == queued['label'] == prefix['CPU_authority']['label']
        and receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt['timed_out']
        and not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] <= 150
        and receipt['gpus'] == queued['gpus'] == launch['gpus'] == []
        and launch['job_sha256'] == prefix['CPU_authority']['manifest']['sha256']
        and queued['source_sha256'] == launch['source_sha256']
        and admitted['dispatch_admitted'] is True and admitted['default_off'] is False
        and receipt['command'] == launch['command']
        and receipt['command'][-1] == str(AUTHORITY)
        and receipt['command'][receipt['command'].index('--plan') + 1] == prefix['CPU_authority']['admitted_plan']['path'],
        'Actual C0 CPU authority/report route required')
    require(prefix['schema'] == 'e2b_TRAIN20_same_initial_policy_earned_prefix_v1'
        and prefix['completed_indices'] == [0, 1] and prefix['pending_indices'] == PENDING
        and prefix['pending_seeds'] == SEEDS[2:] and prefix['all6_qualified'] is False
        and prefix['optimizer_or_quality_qualified'] is False
        and prefix['common_policy'] == report['common_policy'] == policy(report['actor_identity'])
        and prefix['records'] == [{**r, 'epoch_id': AUTHORITY_SHA} for r in report['records']]
        and prefix['epochs'] == [{'epoch_id': AUTHORITY_SHA, 'authority': prefix['authority'],
            'actor_identity': report['actor_identity'], 'closed_owned_cleanup_verified': True,
            'actual_GPU_failure_retained': True}]
        and all(r['actor_identity'] == report['actor_identity'] and r['attempt_index'] == i
            and r['seed'] == SEEDS[i] for i, r in enumerate(prefix['records']))
        and len({r['reset_id'] for r in prefix['records']}) == len({r['rollout_id'] for r in prefix['records']}) == 2,
        'Prefix records/epoch/policy cannot be relabelled or counted twice')
    require(all(r['rollout_id'] == prefix['logical_cycle_id'] + '-attempt' + str(r['attempt_index'])
        for r in prefix['records']), 'Exact original logical cycle required')
    if verify_records:
        for entry in prefix['records']:
            record = pinned(entry['record'])
            summary = geometry(record, entry['attempt_index'], entry['actor_identity'], prefix['logical_cycle_id'])
            require(all(entry[key] == value for key, value in summary.items()), 'Earned archived record bytes/geometry changed')
    return prefix


def load_prefix():
    return validate_prefix(json.loads(PREFIX.read_text()))
