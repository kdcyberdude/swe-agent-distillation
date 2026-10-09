"""Independent original q/episode/cleanup reader for pending2..5; no K6 promotion."""
import json
from pathlib import Path
import types

import e2b_next_TRAIN_summary_projection_pending4_resume_20261008 as worker
import e2b_next_TRAIN_summary_projection_seed1_readout_resume_20261008 as prior
import e2b_summary_visible_projection_resume_20261008 as projection

HERE = Path(__file__).resolve().parent
ORIGINAL = prior.ORIGINAL
ORIGINAL_SHA = prior.ORIGINAL_SHA
PRIOR_SHA = '293d8eb6426cdd527e86258b35cf956cb8bd5f6ff5c4f410699946ee92a5d3da'
summary_coverage = prior.summary_coverage


def verify_candidate_group(group, records, runtime):
    old, prefix, first = worker.validate_prefix()
    worker.require([row['attempt_index'] for row in records] == worker.PENDING
        and worker.policy(runtime['identity']) == old['common_policy'] and runtime['cycle_id'] == first['cycle_id']
        and runtime['identity']['actor_worker_pid'] not in {old['actor_identity']['actor_worker_pid'], prefix['actor_identity']['actor_worker_pid']},
        'Actual pending prefix/common policy/separate epoch differs')
    worker.require(group['schema'] == 'e2b_next_TRAIN_summary_projection_pending4_actual_epoch_v1'
        and group['completed_indices_this_epoch'] == worker.PENDING and group['new_tool_attempts'] == 4
        and group['actor_identity'] == runtime['identity'] and group['logical_cycle_id'] == runtime['cycle_id']
        and group['actual_new_record_geometry'] == [{key: row[key] for key in
            ('attempt_index', 'seed', 'rollout_id', 'reset_id', 'reward', 'calls', 'actions', 'maximum_full_tokens')} for row in records]
        and group['actual_new_rewards'] == [row['reward'] for row in records]
        and group['actual_new_calls'] == sum(row['calls'] for row in records)
        and group['earned_prefix'] == {'path': str(worker.PREFIX), 'sha256': worker.PREFIX_SHA}
        and group['earned_prefix_recollected_or_rewritten'] is False
        and group['summary_input_protocol'] == projection.CONTRACT
        and group['original_raw_source_failure_requalified'] is False
        and group['full_K6_or_variance_or_update_qualified'] is False
        and group['learner_or_export_or_reload_or_restore_called'] is False,
        'Actual pending-only collector metadata or protocol differs')


def module_source():
    worker.require(worker.sha(prior.__file__) == PRIOR_SHA, 'Qualified seed1 strict reader changed')
    source, changes = prior.module_source()
    seams = [
        (Path(prior.worker.__file__).name, Path(worker.__file__).name),
        ("controller['planned_indices']==[1]", "controller['planned_indices']==[2,3,4,5]"),
        ("parent['planned_new_indices']==[1]", "parent['planned_new_indices']==[2,3,4,5]"),
        ("[r['attempt_index'] for r in rows]==[1][:len(rows)] and len(rows)<=1",
         "[r['attempt_index'] for r in rows]==[2,3,4,5][:len(rows)] and len(rows)<=4"),
        ("controller['status']=='NEW_REAL_SEED1_COLLECTOR_RETURNED'", "controller['status']=='NEW_REAL_PENDING4_COLLECTOR_RETURNED'"),
        ("roles['labels']==['actor0','collector1']", "roles['labels']==['actor0','collector2','collector3','collector4','collector5']"),
        ('and len(rows)==1 and not', 'and len(rows)==4 and not'),
        ("'status':'NEW_PROTOCOL_SEED1_REAL_EPISODE_CLOSED' if complete else 'NEW_PROTOCOL_SEED1_FAILURE_RETAINED'",
         "'status':'NEW_PROTOCOL_PENDING4_REAL_EPISODES_CLOSED' if complete else 'NEW_PROTOCOL_PENDING4_FAILURE_RETAINED'"),
        ("'pending_indices':[index for index in range(1,6) if index not in [row['attempt_index'] for row in rows]]",
         "'pending_indices':[index for index in range(2,6) if index not in [row['attempt_index'] for row in rows]]"),
        ("'new_seed1_episode_qualified':complete", "'new_pending4_episodes_qualified':complete"),
    ]
    changed = source
    for before, after in seams:
        worker.require(changed.count(before) == 1, 'Exact pending strict reader seam changed: ' + before)
        changed = changed.replace(before, after)
    recovered = changed
    for before, after in reversed([*changes, *seams]):
        worker.require(recovered.count(after) == 1, 'Ambiguous strict reader source inverse')
        recovered = recovered.replace(after, before)
    worker.require(recovered == ORIGINAL.read_text(), 'Whole original q/episode/cleanup reader inverse changed')
    return changed, [*changes, *seams]


def prepared():
    scope = {'__name__': '_e2b_summary_projection_pending4_independent_reader', '__file__': str(Path(__file__).resolve()),
        'verify_candidate_group': verify_candidate_group, 'summary_coverage': summary_coverage,
        'SUMMARY_INPUT_PROTOCOL': projection.CONTRACT, 'PREFIX': worker.PREFIX, 'PREFIX_SHA': worker.PREFIX_SHA}
    exec(compile(module_source()[0], str(ORIGINAL) + ':explicit-summary-protocol-pending4-readout', 'exec'), scope)
    return types.SimpleNamespace(**scope)


if __name__ == '__main__':
    prepared().main()
