"""Stable base/updated policy learner with independently witnessed native head values."""
from types import FunctionType

import resum_grpo_training_native_value_v2 as _native_policy_source_v4

for name, value in _native_policy_source_v4.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _native_policy_source_v4.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _native_policy_source_v4.__dict__:
        function = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = function

SOURCE_RECORD = LAB / 'reports/resum_grpo_training_native_value_v4_CPU_candidate.json'
ADMISSIONS = LAB / 'orchestration/resum_grpo_training_native_value_admissions_v4.json'
_BASE_CONTRACT = {**_BASE_CONTRACT, 'kind': 'resum_grpo_training_native_value_v4',
    'native_current_policy_witness': 'independent_actual_all3PP_base_or_selected_nonzero_adapter_bytes'}
CONTRACT = dict(_BASE_CONTRACT)


def independent_head_values(binding, case, item, request_ids):
    from native_current_head_policy_verify_v1 import verify_call
    verified = verify_call(binding, case, item['actual_HTTP'])
    if (verified['response_id'] in request_ids
        or verified['verified_policy'] != binding['policy']
        or verified['current_policy_identity_verified'] is not True
        or verified['density_basis'] != HEAD_MODE
        or verified['policy_unchanged_single_update_required'] is not True
        or verified['forced_sampling_logprobs_used_as_current'] is not False
        or verified['original_behavior_scores_replaced'] is not False
        or verified['action_positions'] != case['action_positions']
        or len(verified['current_native_logprobs']) != len(case['generated'])):
        raise ValueError('Every original action needs independent CURRENT head values and exact actual policy witness')
    request_ids.add(verified['response_id'])
    return verified['current_native_logprobs']


_parent_admission = FunctionType(_parent_admission.__code__.replace(co_consts=tuple(
    {'resum_grpo_training_native_value_admissions_v2': 'resum_grpo_training_native_value_admissions_v4',
     'resum_grpo_training_native_value_v2_source_review': 'resum_grpo_training_native_value_v4_source_review'}.get(value, value)
    if isinstance(value, str) else value for value in _parent_admission.__code__.co_consts)), globals())


if __name__ == '__main__':
    main()
