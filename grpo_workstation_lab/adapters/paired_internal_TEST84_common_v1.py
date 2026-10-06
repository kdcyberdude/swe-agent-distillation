"""Fixed prospective internal TEST84; original native and final-P6 gates."""
import ast
import inspect
from pathlib import Path
from types import FunctionType

import paired_internal_validation_common_v2 as original

ROOT, LAB = original.ROOT, original.LAB
c, proof, exports = original.c, original.proof, original.exports
MODEL, MODEL_SHA256 = original.MODEL, original.MODEL_SHA256
require, load, sha, rows = original.require, original.load, original.sha, original.rows
PLAN = LAB / 'reports/prospective_internal_TEST84_BASE_P6_plan_v1.json'
PLAN_SHA = '8d6e8220d27aee4f27d099a356980992a9b36bc64c693f0f7929954026cf71af'
TRAIN_PLAN = original.TRAIN_PLAN
ADJUDICATION = AMENDMENT = PLAN
ARMS = original.ARMS
TASKS = ((84, 'fastapi_14978'),)
SEEDS = (2026100710, 2026100711)
WAVES = ((0, 2), (1, 3))
KIND = 'prospective_internal_TEST84_BASE_P6_v1'


def clone(function, **overrides):
    bound = FunctionType(function.__code__, {**function.__globals__, **overrides},
        function.__name__, function.__defaults__, function.__closure__)
    bound.__kwdefaults__ = function.__kwdefaults__
    return bound


def validation_task(instance):
    ids = load(ROOT / 'benchmarks/task_ids.json')
    require(instance in ids and (ids.index(instance) + 1, instance) in TASKS,
        'Only the fixed canonical TEST84 task admitted')
    contract = load(LAB / 'configs/evaluation_contract_v2.json')
    require(any((task['task_number'], task['instance_id']) == TASKS[0]
        and task['strict_calibration'] is True
        for cluster in contract['partitions']['test'] for task in cluster['tasks']),
        'Frozen strict TEST role required')
    legacy = load(ROOT / 'benchmarks/resum_task_splits.json')
    require(instance in {row['instance_id'] for row in legacy['validation']}
        and instance not in {row['instance_id'] for row in legacy['training'] + legacy['training_smoke']}
        and instance not in legacy['excluded_development_ids'],
        'Old validation only; no known old train/smoke/development admission')
    return TASKS[0][0], False


def plan_gate():
    require(sha(PLAN) == PLAN_SHA, 'Frozen prospective TEST selection changed')
    plan = load(PLAN)
    require(plan['kind'] == KIND and plan['status'] == 'frozen_CPU_metadata_only_before_TEST_outcomes'
        and [(row['task_number'], row['instance_id']) for row in plan['tasks']] == list(TASKS)
        and plan['seeds'] == list(SEEDS) and plan['arms'] == list(ARMS)
        and plan['attempt_count'] == 4 and plan['waves'] == [list(wave) for wave in WAVES]
        and plan['partition'] == 'test' and plan['test_only'] is True
        and plan['retry_count'] == 0 and plan['positive_gain_required'] is False
        and plan['test_outcome_files_read'] is False and plan['task_or_verifier_payloads_read_for_plan'] is False
        and plan['whole_partition_family_clean_claim'] is False and plan['external_clean_holdout_claim'] is False
        and (plan['episode_timeout_seconds'], plan['collector_timeout_seconds']) == (2400, 9900),
        'Exact four-attempt internal TEST plan and scope required')
    for relative, digest in plan['source_sha256'].items():
        require(sha(ROOT / relative) == digest, 'Frozen small-metadata selection source changed')
    require(plan['validation_selection_freeze']['default_policy'] == ARMS[0]
        and plan['validation_selection_freeze']['P6_quality_promotion'] is False
        and plan['candidate_checkpoint']['policy_version'] == 'native-p6'
        and plan['candidate_checkpoint']['updates_completed'] == 6,
        'BASE recommendation and exact research P6 frozen before TEST')
    for _, instance in TASKS:
        validation_task(instance)
    return plan


checked = original.checked
completion_gate = original.completion_gate
strict_saved_qualification = original.strict_saved_qualification
expected_order = clone(original.expected_order, TASKS=TASKS, SEEDS=SEEDS, ARMS=ARMS)


def paired_bindings(bindings):
    base, final = original.paired_bindings(bindings)
    plan = plan_gate()
    require(final['policy']['version'] == 'native-p6'
        and final['policy']['checkpoint'] == plan['candidate_checkpoint']['adapter_tensor_sha256'],
        'Exact final P6 canonical adapter identity required')
    return base, final


# Change only role/count/runner metadata in the original strict manifest gate.
import paired_internal_validation_common_v1 as gate_source
_tree = ast.parse(inspect.getsource(gate_source.manifest_gate))
_changes = {'kind': 0, 'role': 0, 'flag': 0, 'count': 0, 'runner': 0, 'label': 0}
_strings = {'paired_internal_validation_v1': (KIND, 'kind'), 'validation': ('test', 'role'),
    'validation_only': ('test_only', 'flag'),
    'adapters/paired_internal_validation_capture_v1.py': ('adapters/paired_internal_TEST84_capture_v1.py', 'runner'),
    'Exact fresh eight-attempt order required': ('Exact fresh four-attempt TEST order required', 'label')}
for _node in ast.walk(_tree):
    if isinstance(_node, ast.Constant):
        if isinstance(_node.value, str) and _node.value in _strings:
            _node.value, _key = _strings[_node.value]; _changes[_key] += 1
        elif type(_node.value) is int and _node.value == 8:
            _node.value = 4; _changes['count'] += 1
assert _changes == {'kind': 1, 'role': 1, 'flag': 1, 'count': 3, 'runner': 1, 'label': 1}
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())
