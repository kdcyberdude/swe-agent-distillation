"""Held original TRAIN29 suffix1-5; earned attempt0 remains one separate epoch."""
import ast
import hashlib
import importlib
import json
from pathlib import Path
import sys

import e2b_TRAIN29_prompt_tail_attempt0_parent_resume_20261009_v1 as basis
import e2b_next_TRAIN29_group_resume_20261009_v1 as group

HERE = Path(__file__).resolve().parent
PREPARATION = HERE / 'e2b_TRAIN29_prompt_tail_suffix1_5_preparation_resume_20261009_v1.json'
PROOF = HERE / 'e2b_TRAIN29_prompt_tail_suffix1_5_source_proof_resume_20261009_v1.json'
PREFIX = HERE / 'e2b_TRAIN29_attempt0_independent_readout_result_resume_20261009_v1.json'
PREFIX_SHA = '5da30967b617f87fcb031e15b0e08aaf2401fd07e70d0ed16078d5ff0f72f689'
SCHEMA = 'e2b_TRAIN29_original_suffix1_5_prompt_tail_collection_v1'
CYCLE_ID = 'E2BTRAIN29_PROMPTTAIL_OCT09_ATTEMPT0_DIAG0'
require, sha, substitute, function = basis.require, group.sha, basis.substitute, basis.function

SEAMS = (
    ('for index in (0,):', 'for index in range(1,6):'),
    ("len({x['reset_id'] for x in summaries})==len({x['rollout_id'] for x in summaries})==1",
     "len({x['reset_id'] for x in summaries})==len({x['rollout_id'] for x in summaries})==5"),
    ('One independently reset attempt0 must occur once', 'Each original pending attempt1-5 must occur once'),
    ("'schema':'e2b_TRAIN29_actual_attempt0_diagnostic_collection_v1'",
     "'schema':'e2b_TRAIN29_actual_suffix1_5_collection_v1'"),
    ("'genuine_variance_observed':None,'new_tool_attempts':1", "'genuine_variance_observed':None,'new_tool_attempts':5"),
    ("'single_attempt_source_density_requires_independent_readout':True",
     "'suffix_source_density_requires_independent_readout':True,'earned_attempt0':{'path':str(PREFIX),'sha256':PREFIX_SHA},'earned_attempt0_counted_once_and_not_recollected':True"),
    ("'collector_only_schema':'e2b_TRAIN29_attempt0_prompt_tail_parent_v1'",
     "'collector_only_schema':'e2b_TRAIN29_suffix1_5_prompt_tail_parent_v1'"),
    ("'planned_new_indices':[0]", "'planned_new_indices':list(range(1,6))"),
    ("'one_actor_epoch_expected_for_attempt0':True", "'one_actor_epoch_expected_for_suffix1_5':True"),
    ("plan['schema']=='" + basis.SCHEMA + "'", "plan['schema']=='" + SCHEMA + "'"),
    ("'schema':'e2b_TRAIN29_attempt0_prompt_tail_controller_v1'", "'schema':'e2b_TRAIN29_suffix1_5_prompt_tail_controller_v1'"),
    ("'status':'ORIGINAL_ATTEMPT0_DIAGNOSTIC_FAILURE_RETAINED'", "'status':'ORIGINAL_SUFFIX1_5_FAILURE_RETAINED'"),
    ("'planned_indices':[0]", "'planned_indices':list(range(1,6))"),
    ("result['status']='ORIGINAL_ATTEMPT0_DIAGNOSTIC_RETURNED'", "result['status']='ORIGINAL_SUFFIX1_5_RETURNED'"),
    ("        summaries=[]\n", "        _earned_prefix_policy_gate(identity,cycle_id)\n        summaries=[]\n"),
)
SUMMARY_SEAMS = (
    ("plan['planned_indices'] == list(range(6))", "plan['planned_indices'] == list(range(1,6))"),
    ("plan['all6_new_actual_epoch_required'] is True", "plan['all6_new_actual_epoch_required'] is False"),
)


def earned_prefix_policy_gate(identity, cycle_id):
    require(sha(PREFIX) == PREFIX_SHA, 'Earned independent original-attempt0 authority changed')
    prefix = json.loads(PREFIX.read_text())
    require(prefix['schema'] == 'e2b_TRAIN29_original_attempt0_independent_readout_v1'
        and prefix['status'] == 'ORIGINAL_ATTEMPT0_REAL_Q_GRADER_CLEANUP_QUALIFIED'
        and prefix['qualified_indices'] == [0] and prefix['pending_indices'] == list(range(1,6))
        and prefix['owned_cleanup_verified'] is True and prefix['all6_qualified'] is False
        and prefix['optimizer_updates'] is None and prefix['automatic_promotion'] is False
        and prefix['task_number'] == 29 and prefix['instance_id'] == group.TASK
        and prefix['cycle_id'] == cycle_id == CYCLE_ID and group.policy(identity) == prefix['common_policy'],
        'Pending suffix must share the earned initial policy/task/logical cycle without rebinding its epoch')
    link = prefix['record']
    require(sha(link['path']) == link['sha256'], 'Earned actual-attempt0 record changed')
    record = json.loads(Path(link['path']).read_text())
    require(group.geometry(record, 0, prefix['actual_actor_identity'], cycle_id) == prefix['geometry']
        and record['actor_identity'] == prefix['actual_actor_identity'] and record['seed'] == 731731,
        'Earned attempt0 geometry/actor identity differs')
    return prefix


def module_source():
    native, inherited = basis.module_source()
    return substitute(native, SEAMS), [*inherited, *SEAMS]


def source_proof():
    changed, seams = module_source()
    summary = substitute(function(basis.ORIGINAL.read_text(), 'summary_protocol_gate'), SUMMARY_SEAMS)
    compile(changed, str(__file__)+':original-pending-suffix-only', 'exec')
    compile(summary, str(__file__)+':same-summary-image-guards', 'exec')
    collector = function(changed, 'collectors')
    loop = next(n for n in ast.walk(ast.parse(collector)) if isinstance(n, ast.For))
    require(ast.unparse(loop.iter) == 'range(1, 6)' and 'record=collect_attempt(index,identity,cycle_id)' in collector
        and 'summaries.append(geometry(record,index,identity,cycle_id))' in collector,
        'Exactly original pending indices1-5 and geometry required')
    require("'learner_or_export_or_reload_or_restore_called':False" in collector
        and "'population_reward_variance':None" in collector,
        'Suffix cannot claim learner or whole-group variance')
    prefix = json.loads(PREFIX.read_text()); earned_prefix_policy_gate(prefix['actual_actor_identity'], CYCLE_ID)
    return {'schema': 'e2b_TRAIN29_original_suffix1_5_source_proof_v1', 'status': 'SOURCE_INVERSES_AND_EARNED_PREFIX_PASS',
        'source_entry': {'path': str(Path(__file__).resolve()), 'sha256': sha(__file__)},
        'inherited_attempt0_route': {'path': str(Path(basis.__file__).resolve()), 'sha256': sha(basis.__file__)},
        'actual_source_sha256': hashlib.sha256(changed.encode()).hexdigest(), 'source_seams': [list(s) for s in seams],
        'summary_gate_seams': [list(s) for s in SUMMARY_SEAMS], 'summary_gate_sha256': hashlib.sha256(summary.encode()).hexdigest(),
        'qualified_prefix': {'path': str(PREFIX), 'sha256': PREFIX_SHA}, 'dispatch_indices': list(range(1,6)), 'seeds': group.SEEDS[1:],
        'original_outer_prepared_and_target_exit_guard_source_unchanged': True,
        'actor_q_tool_reward_reset_summary_image_original_caps_unchanged': True,
        'attempt0_recollected_or_relabelled': False, 'K6_variance_qualified': False,
        'learner_8192_limit_unchanged_and_current_prefix_exceeds_it': True,
        'framework_GPU_HTTP_Docker_calls': 0, 'runtime_parent_not_instantiated': True}


def root_admission(plan):
    held = json.loads(PREPARATION.read_text())
    require(plan['schema'] == SCHEMA and plan['dispatch_admitted'] is True and plan['default_off'] is False
        and plan['planned_indices'] == list(range(1,6)) and plan['all6_new_actual_epoch_required'] is False,
        'Fresh root admission of original suffix collection required')
    reference = plan['root_source_admission']
    require(sha(reference['path']) == reference['sha256'], 'Root suffix review changed')
    review = json.loads(Path(reference['path']).read_text())
    require(review['schema'] == 'e2b_TRAIN29_suffix1_5_prompt_tail_root_review_v1'
        and review['decision'] == 'admitted_original_suffix1_5_collection'
        and review['source_inventory_verified'] is True and review['resources_and_owners_verified'] is True
        and review['preparation'] == {'path': str(PREPARATION), 'sha256': sha(PREPARATION)}
        and review['source_proof'] == plan['source_proof'] and sha(PROOF) == plan['source_proof']['sha256'],
        'Exact root suffix source/resource review required')
    expected = {**held['source_sha256'], str(PREPARATION): sha(PREPARATION),
                **review.get('additional_sources', {}), reference['path']: reference['sha256']}
    require(plan['source_sha256'] == plan['packet']['source_sha256'] == expected, 'Actual reviewed suffix closure differs')
    mutable = {'default_off', 'dispatch_admitted', 'hold_reason', 'root_source_admission', 'source_sha256', 'packet'}
    require(set(plan) == set(held) and all(plan[k] == v for k,v in held.items() if k not in mutable)
        and plan['packet'] == {**held['packet'], 'source_sha256': expected}, 'Protected suffix contract changed after preparation')
    earned_prefix_policy_gate(plan['packet']['identity'], plan['packet']['cycle_id'])


def runtime_namespace():
    original = importlib.import_module(basis.ORIGINAL.stem)
    summary = substitute(function(basis.ORIGINAL.read_text(), 'summary_protocol_gate'), SUMMARY_SEAMS)
    namespace = {**vars(original), '__file__': str(Path(__file__).resolve()), 'module_source': module_source,
        '_earned_prefix_policy_gate': earned_prefix_policy_gate, 'PREFIX': PREFIX, 'PREFIX_SHA': PREFIX_SHA}
    exec(compile(summary, str(__file__)+':pending-summary-image-contract', 'exec'), namespace)
    exec(compile(function(basis.ORIGINAL.read_text(), 'prepared'), str(basis.ORIGINAL), 'exec'), namespace)
    runtime = namespace['prepared']()
    factory = runtime.prepared
    def prepared(packet):
        import e2b_TRAIN29_prompt_tail_guard_resume_20261009_v1 as tail
        tail.install(packet)
        earned_prefix_policy_gate(packet['identity'], packet['cycle_id'])
        return factory()
    runtime.main.__globals__.update(prepared=prepared, _diagnostic_root_admission=root_admission,
        _earned_prefix_policy_gate=earned_prefix_policy_gate, PREFIX=PREFIX, PREFIX_SHA=PREFIX_SHA)
    return runtime


if __name__ == '__main__':
    if '--run' not in sys.argv[1:] and '--collector' not in sys.argv[1:]:
        print('{"status":"DEFAULT_OFF","framework_GPU_HTTP_Docker_calls":0}')
    else:
        runtime_namespace().main()
