"""Unchanged V2 learner routed to the native activation-nonce verifier fix."""
from types import FunctionType

import resum_grpo_training_native_value_v2 as _native_head_source_v3

for name, value in _native_head_source_v3.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _native_head_source_v3.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _native_head_source_v3.__dict__:
        function = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = function

SOURCE_RECORD = LAB / 'reports/resum_grpo_training_native_value_v3_CPU_candidate.json'
ADMISSIONS = LAB / 'orchestration/resum_grpo_training_native_value_admissions_v3.json'
_BASE_CONTRACT = {**_BASE_CONTRACT, 'kind': 'resum_grpo_training_native_value_v3'}
CONTRACT = dict(_BASE_CONTRACT)

_head_code = independent_head_values.__code__
if _head_code.co_names.count('native_current_head_verify_v1') != 1:
    raise ValueError('Pinned independent head verifier import changed')
independent_head_values = FunctionType(_head_code.replace(co_names=tuple(
    'native_current_head_verify_v2' if name == 'native_current_head_verify_v1' else name
    for name in _head_code.co_names)), globals())

_parent_admission = FunctionType(_parent_admission.__code__.replace(co_consts=tuple(
    {'resum_grpo_training_native_value_admissions_v2': 'resum_grpo_training_native_value_admissions_v3',
     'resum_grpo_training_native_value_v2_source_review': 'resum_grpo_training_native_value_v3_source_review'}.get(value, value)
    if isinstance(value, str) else value for value in _parent_admission.__code__.co_consts)), globals())


if __name__ == '__main__':
    main()
