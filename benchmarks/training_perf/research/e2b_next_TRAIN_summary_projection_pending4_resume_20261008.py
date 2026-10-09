"""Default-off original task7 pending2..5 collection; earned0/1 stay immutable."""
import json
from pathlib import Path
import types

import e2b_next_TRAIN_summary_projection_seed1_resume_20261008 as prior
import e2b_summary_visible_projection_resume_20261008 as projection

HERE = Path(__file__).resolve().parent
ORIGINAL = prior.ORIGINAL
ORIGINAL_SHA = prior.ORIGINAL_SHA
PRIOR_SHA = '6340ffba2bacd2b9959026da353ce3f3d778a8cea13aa0f021dc3060cc115916'
PREFIX = HERE / 'e2b-next-TRAIN7-summary-projection-seed1-readout-resume-20261008-result-v1.json'
PREFIX_SHA = '9a0ca0903e4856237afe7ed2b06ec43d41881fd3779c87bd5ac11b561605bf30'
PENDING = [2, 3, 4, 5]
require, sha, geometry, policy, TASK = prior.require, prior.sha, prior.geometry, prior.policy, prior.TASK


def validate_prefix():
    require(sha(prior.__file__) == PRIOR_SHA and sha(PREFIX) == PREFIX_SHA, 'Sealed seed1 authority changed')
    old, first = prior.validate_prefix()
    report = json.loads(PREFIX.read_text())
    require(report['status'] == 'NEW_PROTOCOL_SEED1_REAL_EPISODE_CLOSED'
        and report['new_seed1_episode_qualified'] is True and report['completed_indices'] == [1]
        and report['pending_indices'] == PENDING and report['actual_real_rewards'] == [0.0]
        and report['all6_qualified'] is False and report['task_id'] == TASK
        and report['summary_input_protocol'] == projection.CONTRACT
        and report['earned_prefix'] == {'path': str(prior.PREFIX), 'sha256': prior.PREFIX_SHA}
        and report['common_policy'] == old['common_policy'] == policy(report['actor_identity'])
        and report['original_semantic_readout']['owned_cleanup_verified'] is True
        and report['old_task5_records_reused'] is False and report['optimizer_updates'] is None
        and report['learner8192_guard_unchanged'] is True and report['automatic_promotion'] is False,
        'Only the qualified actual seed1 and untouched seed0 may form the earned prefix')
    require(len(report['records']) == len(report['summary_coverage']) == 1
        and report['summary_coverage'][0]['attempt_index'] == 1
        and report['summary_coverage'][0]['summary_count'] == 1
        and report['summary_coverage'][0]['actual_projection_branch_exercised'] is True
        and report['summary_coverage'][0]['whole_projected_source_coverage_verified'] is True,
        'Seed1 must retain its actually exercised, complete visible summary coverage')
    entry = report['records'][0]
    require(sha(entry['record']['path']) == entry['record']['sha256'], 'Earned seed1 record changed')
    second = json.loads(Path(entry['record']['path']).read_text())
    summary = geometry(second, 1, report['actor_identity'], first['cycle_id'])
    require(all(entry[key] == value for key, value in summary.items())
        and entry['actor_identity'] == report['actor_identity']
        and report['actor_identity']['actor_worker_pid'] != old['actor_identity']['actor_worker_pid'],
        'Seed1 original geometry or separate actual epoch changed')
    return old, report, first


def remaining_collectors(*, collect_attempt, identity, cycle_id, learn_export, actor_reload, fresh_learner_reload):
    old, prefix, first = validate_prefix()
    require(cycle_id == first['cycle_id'] and policy(identity) == old['common_policy']
        and identity['actor_worker_pid'] not in {old['actor_identity']['actor_worker_pid'], prefix['actor_identity']['actor_worker_pid']},
        'Fresh same-initial-policy actor cannot impersonate either earned epoch')
    summaries = []
    for index in PENDING:
        record = collect_attempt(index, identity, cycle_id)
        summaries.append(geometry(record, index, identity, cycle_id))
    earned = [old['records'][0], prefix['records'][0]]
    combined = [*earned, *summaries]
    require(len({row['seed'] for row in combined}) == len({row['reset_id'] for row in combined})
        == len({row['rollout_id'] for row in combined}) == 6, 'An earned attempt/reset was collected twice')
    return {'schema': 'e2b_next_TRAIN_summary_projection_pending4_actual_epoch_v1',
        'task_id': TASK, 'completed_indices_this_epoch': PENDING, 'new_tool_attempts': 4,
        'actor_identity': identity, 'logical_cycle_id': cycle_id,
        'actual_new_record_geometry': summaries, 'actual_new_rewards': [row['reward'] for row in summaries],
        'actual_new_calls': sum(row['calls'] for row in summaries),
        'earned_prefix': {'path': str(PREFIX), 'sha256': PREFIX_SHA},
        'earned_prefix_recollected_or_rewritten': False, 'summary_input_protocol': projection.CONTRACT,
        'original_raw_source_failure_requalified': False, 'full_K6_or_variance_or_update_qualified': False,
        'optimizer_steps': None, 'learner_or_export_or_reload_or_restore_called': False}


def summary_protocol_gate(plan, packet):
    require(packet.get('summary_input_protocol') == plan.get('summary_input_protocol') == projection.CONTRACT
        and plan.get('pending_indices') == PENDING
        and plan.get('earned_prefix') == {'path': str(PREFIX), 'sha256': PREFIX_SHA}
        and plan.get('original_raw_protocol_failure_retained') is True,
        'Explicit pending2..5 protocol and prefix admission required')
    old, prefix, _ = validate_prefix()
    required = [Path(__file__), Path(prior.__file__), Path(projection.__file__), PREFIX,
        prior.PREFIX, prior.AUDIT, Path(prefix['records'][0]['record']['path']), *projection.HELPERS]
    require(all(packet['source_sha256'].get(str(path)) == sha(path) for path in required),
        'Projection, earned records and exact current helpers must be pinned')


def module_source():
    require(sha(prior.__file__) == PRIOR_SHA, 'Qualified seed1 collector changed')
    source, changes = prior.module_source()
    seams = [
        ("'planned_new_indices':[1]", "'planned_new_indices':[2,3,4,5]"),
        ("'planned_indices':[1]", "'planned_indices':[2,3,4,5]"),
        ('e2b_next_TRAIN_summary_projection_seed1_preparation_v1', 'e2b_next_TRAIN_summary_projection_pending4_preparation_v1'),
        ("result['status']='NEW_REAL_SEED1_COLLECTOR_RETURNED'", "result['status']='NEW_REAL_PENDING4_COLLECTOR_RETURNED'"),
    ]
    changed = source
    for before, after in seams:
        require(changed.count(before) == 1, 'Exact pending collector seam changed: ' + before)
        changed = changed.replace(before, after)
    recovered = changed
    for before, after in reversed([*changes, *seams]):
        require(recovered.count(after) == 1, 'Ambiguous original collector source inverse')
        recovered = recovered.replace(after, before)
    require(recovered == ORIGINAL.read_text(), 'Whole original collector source inverse changed')
    return changed, [*changes, *seams]


def prepared():
    scope = {'__name__': '_e2b_summary_projection_pending4_collector', '__file__': str(Path(__file__).resolve()),
        'summary_bind_runner': projection.bind_runner, 'remaining_collectors': remaining_collectors,
        'summary_protocol_gate': summary_protocol_gate, 'SUMMARY_INPUT_PROTOCOL': projection.CONTRACT}
    exec(compile(module_source()[0], str(ORIGINAL) + ':explicit-summary-protocol-pending4', 'exec'), scope)
    return types.SimpleNamespace(**scope)


if __name__ == '__main__':
    prepared().main()
