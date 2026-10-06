"""Original V5 objective; explicit three-actor per-attempt native proof."""
import ast
import copy
from types import FunctionType

import resum_grpo_training_native_value_v5 as _single_source_v6
for name, value in _single_source_v6.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in _single_source_v6.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _single_source_v6.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound
import PP1_three_actor_binding_v1 as multi

SOURCE_RECORD = LAB / 'reports/PP1_three_actor_K6_v1_CPU_candidate.json'
ADMISSIONS = LAB / 'orchestration/resum_grpo_training_native_value_admissions_v6.json'
_BASE_CONTRACT = {**_BASE_CONTRACT, 'kind': 'resum_grpo_training_native_value_v6',
    'native_current_policy_witness': 'explicit_three_PP1_all60_per_attempt_owner_selected_nonzero_adapter_bytes',
    'native_policy_binding_schemas': [2], 'acting_actor_count': 3, 'per_attempt_actor_binding_required': True}
CONTRACT = dict(_BASE_CONTRACT)

_multi_tree_v6 = copy.deepcopy(_single_source_v6.frozen._native_policy_source_v4._head_tree)
_multi_changes_v6 = {'schema': 0, 'kind': 0, 'binding': 0, 'alias': 0, 'case': 0}
for node in ast.walk(_multi_tree_v6):
    if isinstance(node, ast.Compare) and ast.unparse(node) == "proof.get('schema_version') != 1":
        node.comparators[0] = ast.Constant(2); _multi_changes_v6['schema'] += 1
    if isinstance(node, ast.Constant) and node.value == 'resum_native_current_action_values_v1':
        node.value = 'resum_multi_actor_native_current_action_values_v1'; _multi_changes_v6['kind'] += 1
    if isinstance(node, ast.Assign) and ast.unparse(node) == "binding = capture.validate_binding(proof['binding'])":
        node.value = ast.parse("multi.validate_group_bundle(group, proof['actor_binding_bundle'])['actors'][0]", mode='eval').body
        _multi_changes_v6['binding'] += 1
    if isinstance(node, ast.Subscript) and ast.unparse(node) == "proof['binding']['policy']['alias']":
        node.value = ast.parse("binding['policy']", mode='eval').body
        _multi_changes_v6['alias'] += 1
    if isinstance(node, ast.If) and ast.unparse(node.test) == "item.get('density_mode') == HEAD_MODE":
        node.body.insert(0, ast.parse("binding = multi.case_binding(group, proof['actor_binding_bundle'], case, item)").body[0])
        _multi_changes_v6['case'] += 1
if _multi_changes_v6 != {'schema': 1, 'kind': 1, 'binding': 1, 'alias': 1, 'case': 1}:
    raise ValueError('Exact original native parser boundaries required')
exec(compile(ast.fix_missing_locations(_multi_tree_v6), __file__, 'exec'), globals())

_parent_admission = FunctionType(_parent_admission.__code__.replace(co_consts=tuple(
    {'resum_grpo_training_native_value_admissions_v5': 'resum_grpo_training_native_value_admissions_v6',
     'resum_grpo_training_native_value_v5_source_review': 'resum_grpo_training_native_value_v6_source_review'}.get(value, value)
    if isinstance(value, str) else value for value in _parent_admission.__code__.co_consts)), globals())


def verify_resume(path, policy_version, policy_checkpoint, base_sha256, prepared_sha256):
    metadata = plain_json.loads((path / 'training_state.json').read_text())
    kind = metadata.get('contract', {}).get('kind')
    if kind not in ('resum_grpo_training_native_value_v4', 'resum_grpo_training_native_value_v5'):
        if _RESUME_COMPATIBILITY is not None:
            raise ValueError('Original checkpoint compatibility cannot apply to a V6 checkpoint')
        return _same_contract_resume(path, policy_version, policy_checkpoint, base_sha256, prepared_sha256)
    if _RESUME_COMPATIBILITY is None:
        raise ValueError('Original V4/V5 to V6 requires explicit --resume-compatibility')
    from native_value_PP1_multi_resume_compatibility_v1 import verify_compatibility, original_learner
    verify_compatibility(_RESUME_COMPATIBILITY, path, CONTRACT, SOURCE_RECORD)
    previous = original_learner(kind)
    previous.configure_policy_factory(CONTRACT['policy_factory'])
    return previous._same_contract_resume(path, policy_version, policy_checkpoint, base_sha256, prepared_sha256) if kind.endswith('v5') else previous.verify_resume(path, policy_version, policy_checkpoint, base_sha256, prepared_sha256)


if __name__ == '__main__': main()
