"""Original episode/q/graph/reset/image gates on suffix2..5 plus exact earned0/1."""
from pathlib import Path
import types

import e2b_next_TRAIN20_readout_resume_20261008_v2 as original
import e2b_next_TRAIN20_partial_readout_source_overlay_resume_20261008_v1 as overlay
import e2b_next_TRAIN20_suffix_collector_resume_20261008_v1 as worker
from e2b_next_TRAIN20_suffix_group_resume_20261008_v1 import PREFIX, PENDING, load_prefix

require, sha = worker.require, worker.sha


def suffix_contract_gate(plan, packet):
    require(plan['pending_indices'] == plan['planned_indices'] == PENDING
        and plan['earned_prefix'] == {'path': str(PREFIX), 'sha256': sha(PREFIX)}
        and plan['explicit_original_multi_epoch_resume'] is True
        and plan['all6_new_actual_epoch_required'] is False and plan['no_prior_records_as_new_group'] is False
        and plan['collector_only'] is True and plan['optimizer_or_fullcycle_or_quality_admitted'] is False
        and plan['summary_input_protocol'] == packet['summary_input_protocol'] == worker.original.image.projection.CONTRACT
        and plan['Docker_image_alias_contract'] == packet['Docker_image_alias_contract'] == worker.original.image.CONTRACT
        and 'agent_syntax_grade_contract' not in packet, 'Exact original multi-epoch suffix contract required')


def module_source():
    before = original.module_source()[0]
    old_complete = """        group=parent['cycle'];mean=sum(r['reward'] for r in rows)/6;variance=sum((r['reward']-mean)**2 for r in rows)/6
        require(group['schema']=='e2b_next_TRAIN_resident_actor_complete_K6_collection_v1'
            and group['all6_new_reset_attempts']==[{k:r[k] for k in ('attempt_index','seed','rollout_id','reset_id','reward','calls','actions','maximum_full_tokens')} for r in rows]
            and group['rewards']==[r['reward'] for r in rows] and group['population_reward_variance']==variance
            and group['original_zero_variance_skip_required']==(variance==0) and group['genuine_variance_observed']==(variance>0)
            and group['learner_or_export_or_reload_or_restore_called'] is False,'Whole newgroup summary/objective observation differs')"""
    new_complete = """        group=parent['cycle'];combined=prefix['records']+rows
        require(len({r['reset_id'] for r in combined})==len({r['rollout_id'] for r in combined})==6,
            'Every earned and new reset/rollout must count once')
        mean=sum(r['reward'] for r in combined)/6;variance=sum((r['reward']-mean)**2 for r in combined)/6
        require(group['schema']=='e2b_TRAIN20_suffix_original_actual_epoch_v1'
            and group['completed_indices_this_epoch']==PENDING and group['new_tool_attempts']==4
            and group['all4_new_reset_attempts']==[{k:r[k] for k in ('attempt_index','seed','rollout_id','reset_id','reward','calls','actions','maximum_full_tokens')} for r in rows]
            and group['earned_prefix']==executed['earned_prefix'] and group['actor_identity']==runtime['identity']
            and group['logical_cycle_id']==prefix['logical_cycle_id']
            and group['rewards_this_epoch']==[r['reward'] for r in rows]
            and group['actual_new_calls']==sum(r['calls'] for r in rows) and group['actual_new_actions']==sum(r['actions'] for r in rows)
            and group['optimizer_steps'] is None and group['full_K6_requires_independent_multi_epoch_readout'] is True
            and group['fullcycle_or_update_or_quality_qualified'] is False
            and group['learner_or_export_or_reload_or_restore_called'] is False,'Original suffix summary/objective observation differs')"""
    seams = [
        (Path(original.worker.__file__).name, Path(worker.__file__).name),
        ("summary_protocol_gate(executed, packet)", "suffix_contract_gate(executed, packet)"),
        ("controller=read(job/'worker/next-TRAIN-collector-controller.json')", "controller=read(job/'worker/pending-collectors-controller.json')"),
        ("controller['schema']=='e2b_next_TRAIN_resident_K6_collector_controller_v1'", "controller['schema']=='e2b_TRAIN20_suffix_original_controller_v1'"),
        ("controller['planned_indices']==list(range(6))", "controller['pending_indices']==PENDING and controller['actual_phase_resource_route']==route and controller['collector_only'] is True and controller['learner_ceiling_modified'] is False and controller['full_K6_or_update_qualified'] is False"),
        ("parent['collector_only_schema']=='e2b_next_TRAIN_resident_actor_parent_v1'", "parent['collector_only_schema']=='e2b_TRAIN20_suffix_original_parent_v1'"),
        ("parent['planned_new_indices']==list(range(6))", "parent['planned_new_indices']==PENDING and parent['earned_prefix']==executed['earned_prefix'] and parent['explicit_original_multi_epoch_resume'] is True and parent['old_attempts_recollected'] is False"),
        ("parent['old_attempts_reused'] is False and parent['one_actor_epoch_expected_for_all6'] is True", "parent['old_attempts_reused'] is True and parent['one_actor_epoch_expected_for_all6'] is False"),
        ("semantic=scope['detailed'](job);runtime=read(directory/'runtime-packet.json');task_gate(runtime)", "semantic=scope['detailed'](job);runtime=read(directory/'runtime-packet.json');task_gate(runtime)\n    prefix=load_prefix()\n    require(runtime['cycle_id']==prefix['logical_cycle_id'] and policy(runtime['identity'])==prefix['common_policy'] and runtime['identity']['actor_worker_pid'] not in {e['actor_identity']['actor_worker_pid'] for e in prefix['epochs']},'Actual suffix owner/cycle/initial policy differs')"),
        ("[r['attempt_index'] for r in rows]==list(range(len(rows))) and len(rows)<=6", "[r['attempt_index'] for r in rows]==PENDING[:len(rows)] and len(rows)<=4"),
        ("controller['collection_returned'] is True and controller['status']=='NEW_REAL_K6_COLLECTOR_RETURNED'", "controller['collector_only_returned'] is True and controller['status']=='ORIGINAL_SUFFIX2_TO5_COLLECTOR_RETURNED'"),
        ("roles['labels']==['actor0',*[f'collector{i}' for i in range(6)]]", "roles['labels']==['actor0',*[f'collector{i}' for i in PENDING]]"),
        ("and len(rows)==6 and not(directory/'cpu-partition-rejection.json').exists()", "and len(rows)==4 and not(directory/'cpu-partition-rejection.json').exists()"),
        (old_complete, new_complete),
        ("    else:variance=None\n    return", "    else:variance=None\n    suffix_rows=rows;rows=prefix['records']+suffix_rows\n    require([r['attempt_index'] for r in rows]==list(range(len(rows))) and len({r['reset_id'] for r in rows})==len({r['rollout_id'] for r in rows})==len(rows),'Multi-epoch records are unique and counted once')\n    return"),
        ("'SIX_NEW_REAL_TRAIN_ATTEMPTS_ONE_ACTUAL_EPOCH_CLOSED' if complete else 'PARTIAL_NEW_TRAIN_GROUP_FAILURE_RETAINED'", "'SIX_ORIGINAL_TRAIN20_ATTEMPTS_TWO_ACTUAL_EPOCHS_CLOSED' if complete else 'PARTIAL_ORIGINAL_TRAIN20_SUFFIX_FAILURE_RETAINED'"),
        ("'records':rows,'completed_indices'", "'records':rows,'new_records':suffix_rows,'earned_prefix':executed['earned_prefix'],'epochs':prefix['epochs']+[{'actor_identity':runtime['identity'],'actual_GPU_receipt':{'path':str(job/'receipt.json'),'sha256':sha(job/'receipt.json')},'closed_owned_cleanup_verified':semantic['owned_cleanup_verified']}],'explicit_original_multi_epoch_resume':True,'completed_indices'"),
    ]
    after = before
    for old, new in seams:
        require(after.count(old) == 1, 'Unique suffix readout seam changed: ' + old[:90])
        after = after.replace(old, new)
    recovered = after
    for old, new in reversed(seams):
        require(recovered.count(new) == 1, 'Ambiguous suffix readout inverse')
        recovered = recovered.replace(new, old)
    require(recovered == before, 'Original episode/q/graph/reset/image/cleanup readout source differs outside explicit epoch membership')
    return after, seams


def prepared():
    namespace = {'__name__': '_TRAIN20_original_suffix_reader', '__file__': str(Path(__file__).resolve()),
        'actual_task_coverage': original.actual_task_coverage, 'suffix_contract_gate': suffix_contract_gate,
        'PENDING': PENDING, 'load_prefix': load_prefix}
    exec(compile(module_source()[0], str(original.ORIGINAL)+':explicit-original-multi-epoch-suffix', 'exec'), namespace)
    scope = {**overlay.admission_basis.admitted.__globals__, 'WORKER': Path(worker.__file__),
        '_source_closed_packet': overlay.source_closed_packet}
    exec(compile(overlay.admitted_source()[1], str(Path(overlay.admission_basis.__file__))+':suffix-source-closed-packet', 'exec'), scope)
    namespace['admitted'] = scope['admitted']
    return types.SimpleNamespace(**namespace)


if __name__ == '__main__':
    prepared().main()
