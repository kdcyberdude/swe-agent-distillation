"""Held original seed1 collector under an explicit auxiliary summary protocol.

The original failed seed1 stays failed. This creates a fresh reset and actual
episode under a new summary-input protocol; the already-earned seed0 remains
a separate untouched record with no summary calls, subject to root admission.
"""
import ast
import hashlib
import json
from pathlib import Path
import types

from e2b_next_TRAIN_group_resume_20261008 import geometry, policy, require, sha, TASK
import e2b_summary_visible_projection_resume_20261008 as projection

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE / 'e2b_next_TRAIN_collector_v2_resume_20261008.py'
ORIGINAL_SHA = '0d529c3c7ea3965e0b80b03c5ac9d364de5aebf6a7932a6bd3e7130ef156563d'
PREFIX = HERE / 'e2b-next-TRAIN-group-readout-resume-20261008-result-v2.json'
PREFIX_SHA = '7945efc1d85aa96599dc65868722af126bda452f9cb82caf37cf71e7393daebe'
AUDIT = HERE / 'e2b-next-TRAIN7-summary-failure-resume-20261008-audit-v1.json'


def validate_prefix():
    require(sha(PREFIX) == PREFIX_SHA, 'Sealed actual task7 prefix changed')
    prefix = json.loads(PREFIX.read_text())
    require(prefix['completed_indices'] == [0] and prefix['actual_real_rewards'] == [0.0]
            and prefix['all6_qualified'] is False and prefix['task_id'] == TASK
            and prefix['old_task5_records_reused'] is False, 'Only original earned task7 seed0 may be referenced')
    record_ref = prefix['records'][0]['record']
    require(sha(record_ref['path']) == record_ref['sha256'], 'Actual earned seed0 record changed')
    record = json.loads(Path(record_ref['path']).read_text())
    stats = json.loads(Path(record_ref['path']).with_name('context_stats.json').read_text())
    require(stats['summary_count'] == stats['summary_input_tokens'] == stats['summary_output_tokens'] == 0
            and stats['summary_seconds'] == 0 and stats['context_errors'] == [],
            'Earned prefix used a different summary-input protocol')
    audit = json.loads(AUDIT.read_text())
    require(audit['status'] == 'CPU_PROJECTION_AND_TOKENIZER_PARITY_PASS'
            and audit['sealed_original_readout'] == {'path': str(PREFIX), 'sha256': PREFIX_SHA}
            and audit['old_attempt0_branch_semantic_identity']['sealed_record'] == record_ref
            and audit['model_visible_all_fields_conserved'] is True,
            'Retained actual branch identity proof required')
    geometry(record, 0, prefix['actor_identity'], record['cycle_id'])
    return prefix, record


def remaining_collectors(*, collect_attempt, identity, cycle_id, learn_export, actor_reload, fresh_learner_reload):
    prefix, earned = validate_prefix()
    require(cycle_id == earned['cycle_id'] and policy(identity) == prefix['common_policy']
            and identity['actor_worker_pid'] != prefix['actor_identity']['actor_worker_pid'],
            'Fresh same-initial-policy actor cannot impersonate the earned epoch')
    record = collect_attempt(1, identity, cycle_id)
    summary = geometry(record, 1, identity, cycle_id)
    return {'schema': 'e2b_next_TRAIN_summary_projection_seed1_actual_epoch_v1',
            'task_id': TASK, 'completed_indices_this_epoch': [1], 'new_tool_attempts': 1,
            'actor_identity': identity, 'logical_cycle_id': cycle_id,
            'actual_new_record_geometry': summary, 'actual_new_rewards': [record['reward']],
            'actual_new_calls': len(record['segments']),
            'earned_prefix': {'path': str(PREFIX), 'sha256': PREFIX_SHA},
            'earned_prefix_recollected_or_rewritten': False,
            'summary_input_protocol': projection.CONTRACT,
            'original_raw_source_failure_requalified': False,
            'full_K6_or_variance_or_update_qualified': False,
            'optimizer_steps': None, 'learner_or_export_or_reload_or_restore_called': False}


def module_source():
    require(sha(ORIGINAL) == ORIGINAL_SHA, 'Original task7 collector source changed')
    source = ORIGINAL.read_text()
    prepared = next(node for node in ast.parse(source).body
                    if isinstance(node, ast.FunctionDef) and node.name == 'prepared')
    collectors = next(node for node in prepared.body if isinstance(node, ast.FunctionDef) and node.name == 'collectors')
    seams = [
        ("        'install_capture':install_capture,'resource_task_collector':resource_task_collector,",
         "        'install_capture':install_capture,'resource_task_collector':resource_task_collector,'bind_runner':summary_bind_runner,"),
        (ast.get_source_segment(source, collectors), 'collectors = remaining_collectors'),
        ("'planned_new_indices':list(range(6))", "'planned_new_indices':[1]"),
        ("'one_actor_epoch_expected_for_all6':True", "'one_actor_epoch_expected_for_all6':False"),
        ("'planned_indices':list(range(6))", "'planned_indices':[1]"),
        ("plan['schema']=='e2b_next_TRAIN_resident_K6_collector_preparation_v1'",
         "plan['schema']=='e2b_next_TRAIN_summary_projection_seed1_preparation_v1'"),
        ("    packet=copy.deepcopy(plan['packet']);task_gate(packet)\n",
         "    packet=copy.deepcopy(plan['packet']);task_gate(packet)\n    summary_protocol_gate(plan, packet)\n"),
        ("    task_gate(packet)\n    require(packet['rollout_budget']==eight.BUDGET",
         "    task_gate(packet)\n    require(packet.get('summary_input_protocol') == SUMMARY_INPUT_PROTOCOL, 'Explicit new auxiliary summary protocol required')\n    require(packet['rollout_budget']==eight.BUDGET"),
        ("result['status']='NEW_REAL_K6_COLLECTOR_RETURNED'", "result['status']='NEW_REAL_SEED1_COLLECTOR_RETURNED'"),
    ]
    changed = source
    for before, after in seams:
        require(changed.count(before) == 1, 'Exact collector integration seam changed: ' + before[:80])
        changed = changed.replace(before, after)
    recovered = changed
    for before, after in reversed(seams):
        require(recovered.count(after) == 1, 'Ambiguous collector source inverse')
        recovered = recovered.replace(after, before)
    require(recovered == source, 'Whole original collector source inverse changed')
    return changed, seams


def summary_protocol_gate(plan, packet):
    require(packet.get('summary_input_protocol') == projection.CONTRACT
            and plan.get('summary_input_protocol') == projection.CONTRACT
            and plan.get('pending_indices') == [1]
            and plan.get('earned_prefix') == {'path': str(PREFIX), 'sha256': PREFIX_SHA}
            and plan.get('original_raw_protocol_failure_retained') is True,
            'Explicit held variant/prefix/seed1 root admission required')
    require(all(packet['source_sha256'].get(str(path)) == sha(path)
                for path in (Path(__file__), Path(projection.__file__), AUDIT, PREFIX, *projection.HELPERS)),
            'Auxiliary projection/prefix/helper proof sources are not pinned')
    validate_prefix()


def prepared():
    scope = {'__name__': '_e2b_summary_projection_seed1_collector', '__file__': str(Path(__file__).resolve()),
             'summary_bind_runner': projection.bind_runner, 'remaining_collectors': remaining_collectors,
             'summary_protocol_gate': summary_protocol_gate, 'SUMMARY_INPUT_PROTOCOL': projection.CONTRACT}
    exec(compile(module_source()[0], str(ORIGINAL) + ':explicit-summary-protocol-seed1', 'exec'), scope)
    return types.SimpleNamespace(**scope)


if __name__ == '__main__':
    prepared().main()
