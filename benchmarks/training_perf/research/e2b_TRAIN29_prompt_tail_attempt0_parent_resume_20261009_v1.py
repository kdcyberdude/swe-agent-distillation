"""Default-off original TRAIN29 attempt0 and grader; no K6/learner admission."""
import ast
import hashlib
import importlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE / 'e2b_next_TRAIN29_collector_resume_20261009_v1.py'
ORIGINAL_SHA = 'abb0bc94856725b14da70b15f838658219e75cd782171b6f2f587f94e8c0c7c2'
BASIS = HERE / 'e2b_next_TRAIN_collector_v2_resume_20261008.py'
BASIS_SHA = '0d529c3c7ea3965e0b80b03c5ac9d364de5aebf6a7932a6bd3e7130ef156563d'
PREPARATION = HERE / 'e2b_TRAIN29_prompt_tail_attempt0_preparation_resume_20261009_v1.json'
PROOF = HERE / 'e2b_TRAIN29_prompt_tail_attempt0_source_proof_resume_20261009_v1.json'
SCHEMA = 'e2b_TRAIN29_original_attempt0_prompt_tail_diagnostic_v1'


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def function(source, name):
    nodes = [n for n in ast.walk(ast.parse(source))
             if isinstance(n, ast.FunctionDef) and n.name == name]
    require(len(nodes) == 1, 'Unique original source function changed: ' + name)
    return ast.get_source_segment(source, nodes[0])


def substitute(source, seams):
    changed = source
    for before, after in seams:
        require(changed.count(before) == 1, 'Unique one-attempt seam changed: ' + before)
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(seams):
        require(inverse.count(after) == 1, 'Ambiguous one-attempt source inverse')
        inverse = inverse.replace(after, before, 1)
    require(inverse == source, 'Original task/actor/q/grader/resource source inverse differs')
    return changed


SEAMS = (
    ('for index in range(6):', 'for index in (0,):'),
    ("len({x['reset_id'] for x in summaries})==len({x['rollout_id'] for x in summaries})==6",
     "len({x['reset_id'] for x in summaries})==len({x['rollout_id'] for x in summaries})==1"),
    ('All six independently reset attempts must occur once', 'One independently reset attempt0 must occur once'),
    ("rewards=[x['reward'] for x in summaries];mean=sum(rewards)/6\n        variance=sum((x-mean)**2 for x in rewards)/6",
     "rewards=[x['reward'] for x in summaries]  # A single reward cannot qualify K6 variance."),
    ("'schema':'e2b_next_TRAIN_resident_actor_complete_K6_collection_v1'",
     "'schema':'e2b_TRAIN29_actual_attempt0_diagnostic_collection_v1'"),
    ("'all6_new_reset_attempts':summaries", "'new_reset_attempts':summaries"),
    ("'population_reward_variance':variance,'original_zero_variance_skip_required':variance==0",
     "'population_reward_variance':None,'original_zero_variance_skip_required':None"),
    ("'genuine_variance_observed':variance>0,'new_tool_attempts':6",
     "'genuine_variance_observed':None,'new_tool_attempts':1"),
    ("'all6_source_density_requires_independent_readout':True",
     "'single_attempt_source_density_requires_independent_readout':True"),
    ("'collector_only_schema':'e2b_next_TRAIN_resident_actor_parent_v1'",
     "'collector_only_schema':'e2b_TRAIN29_attempt0_prompt_tail_parent_v1'"),
    ("'planned_new_indices':list(range(6))", "'planned_new_indices':[0]"),
    ("'one_actor_epoch_expected_for_all6':True", "'one_actor_epoch_expected_for_attempt0':True"),
    ("        runtime=prepared()\n        import e2b_decode_graph_cycle_resources_v2_resume_20261008 as resources\n",
     "        import e2b_decode_graph_cycle_resources_v2_resume_20261008 as resources\n"),
    ("packet=json.loads(Path(sys.argv[sys.argv.index('--packet')+1]).read_text());task_gate(packet)",
     "packet=json.loads(Path(sys.argv[sys.argv.index('--packet')+1]).read_text());task_gate(packet);runtime=prepared(packet)"),
    ('    plan=json.loads(a.plan.read_text())\n',
     '    plan=json.loads(a.plan.read_text())\n    _diagnostic_root_admission(plan)\n'),
    ("plan['schema']=='e2b_next_TRAIN29_resident_K6_preparation_v1'", "plan['schema']=='" + SCHEMA + "'"),
    ("'schema':'e2b_next_TRAIN_resident_K6_collector_controller_v1'",
     "'schema':'e2b_TRAIN29_attempt0_prompt_tail_controller_v1'"),
    ("'status':'NEW_REAL_GROUP_FAILURE_RETAINED'", "'status':'ORIGINAL_ATTEMPT0_DIAGNOSTIC_FAILURE_RETAINED'"),
    ("'planned_indices':list(range(6))", "'planned_indices':[0]"),
    ('runtime=prepared();parent=', 'runtime=prepared(packet);parent='),
    ("result['status']='NEW_REAL_K6_COLLECTOR_RETURNED'", "result['status']='ORIGINAL_ATTEMPT0_DIAGNOSTIC_RETURNED'"),
)
SUMMARY_SEAMS = (
    ("plan['planned_indices'] == list(range(6))", "plan['planned_indices'] == [0]"),
    ("plan['all6_new_actual_epoch_required'] is True", "plan['all6_new_actual_epoch_required'] is False"),
)


def module_source():
    require(sha(ORIGINAL) == ORIGINAL_SHA and sha(BASIS) == BASIS_SHA,
            'Original qualified TRAIN29 source route changed')
    namespace = {'ORIGINAL': BASIS, 'ORIGINAL_SHA': BASIS_SHA, 'require': require, 'sha': sha}
    exec(compile(function(ORIGINAL.read_text(), 'module_source'), str(ORIGINAL), 'exec'), namespace)
    native, inherited = namespace['module_source']()
    return substitute(native, SEAMS), [*inherited, *SEAMS]


def source_proof():
    changed, seams = module_source()
    summary = function(ORIGINAL.read_text(), 'summary_protocol_gate')
    altered_summary = substitute(summary, SUMMARY_SEAMS)
    compile(changed, str(__file__) + ':one-attempt-source-proof', 'exec')
    compile(altered_summary, str(__file__) + ':summary-protocol-source-proof', 'exec')
    collector = function(changed, 'collectors')
    tree = ast.parse(collector)
    loop = next(n for n in ast.walk(tree) if isinstance(n, ast.For))
    require(ast.literal_eval(loop.iter) == (0,), 'Exactly original attempt0 must be dispatched')
    require("record=collect_attempt(index,identity,cycle_id)" in collector
        and "summaries.append(geometry(record,index,identity,cycle_id))" in collector
        and "'learner_or_export_or_reload_or_restore_called':False" in collector,
        'Original collection/grading geometry or no-learner scope changed')
    return {'schema': 'e2b_TRAIN29_attempt0_prompt_tail_source_proof_v1',
        'status': 'COMPLETE_METADATA_SOURCE_INVERSES_PASS',
        'original_facade': {'path': str(ORIGINAL), 'sha256': ORIGINAL_SHA},
        'original_template': {'path': str(BASIS), 'sha256': BASIS_SHA},
        'actual_source_sha256': hashlib.sha256(changed.encode()).hexdigest(),
        'summary_gate_source_sha256': hashlib.sha256(altered_summary.encode()).hexdigest(),
        'source_seams': [list(s) for s in seams], 'summary_gate_seams': [list(s) for s in SUMMARY_SEAMS],
        'original_outer_prepared_and_target_exit_guard_source_unchanged': True,
        'collectors_dispatch_exact_indices': [0], 'K6_variance': None,
        'original_episode_and_grader_and_sampler_and_actor_arithmetic_unchanged': True,
        'framework_GPU_HTTP_Docker_calls': 0, 'runtime_parent_not_instantiated': True}


def root_admission(plan):
    held = json.loads(PREPARATION.read_text())
    require(plan['schema'] == SCHEMA and plan['dispatch_admitted'] is True
        and plan['default_off'] is False and plan['planned_indices'] == [0]
        and plan['all6_new_actual_epoch_required'] is False,
        'Fresh root-admitted one-attempt diagnostic required')
    reference = plan['root_source_admission']
    require(sha(reference['path']) == reference['sha256'], 'Root review changed')
    review = json.loads(Path(reference['path']).read_text())
    require(review['schema'] == 'e2b_TRAIN29_attempt0_prompt_tail_root_review_v1'
        and review['decision'] == 'admitted_one_attempt_diagnostic'
        and review['source_inventory_verified'] is True and review['resources_and_owners_verified'] is True
        and review['preparation'] == {'path': str(PREPARATION), 'sha256': sha(PREPARATION)}
        and review['source_proof'] == plan['source_proof']
        and sha(PROOF) == plan['source_proof']['sha256'], 'Exact prospective root/source review required')
    expected = {**held['source_sha256'], str(PREPARATION): sha(PREPARATION),
                **review.get('additional_sources', {}), reference['path']: reference['sha256']}
    require(plan['source_sha256'] == plan['packet']['source_sha256'] == expected,
            'Exact reviewed source/packet inventory differs')
    mutable = {'default_off', 'dispatch_admitted', 'hold_reason', 'root_source_admission', 'source_sha256', 'packet'}
    require(set(plan) == set(held) and all(plan[k] == v for k, v in held.items() if k not in mutable)
        and plan['packet'] == {**held['packet'], 'source_sha256': expected},
        'Protected original diagnostic recipe changed after preparation')


def runtime_namespace():
    require(sha(ORIGINAL) == ORIGINAL_SHA, 'Frozen qualified TRAIN29 facade changed')
    original = importlib.import_module(ORIGINAL.stem)
    summary = substitute(function(ORIGINAL.read_text(), 'summary_protocol_gate'), SUMMARY_SEAMS)
    namespace = {**vars(original), '__file__': str(Path(__file__).resolve()), 'module_source': module_source}
    exec(compile(summary, str(__file__) + ':one-attempt-summary-image-contract', 'exec'), namespace)
    exec(compile(function(ORIGINAL.read_text(), 'prepared'), str(ORIGINAL), 'exec'), namespace)
    runtime = namespace['prepared']()  # Original outer factory/target-exit guard.
    factory = runtime.prepared
    def prepared(packet):
        import e2b_TRAIN29_prompt_tail_guard_resume_20261009_v1 as tail
        tail.install(packet)
        return factory()
    runtime.main.__globals__.update(prepared=prepared, _diagnostic_root_admission=root_admission)
    return runtime


if __name__ == '__main__':
    if '--run' not in sys.argv[1:] and '--collector' not in sys.argv[1:]:
        print('{"status":"DEFAULT_OFF","framework_GPU_HTTP_Docker_calls":0}')
    else:
        runtime_namespace().main()
