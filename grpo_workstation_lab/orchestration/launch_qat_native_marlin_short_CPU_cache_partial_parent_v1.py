"""First-real-call-per-rank cache component; never a complete K6/speed gate."""
from types import FunctionType

import launch_qat_native_marlin_short_CPU_cache_parent_v1 as _partial_cache_parent_template_v1

for name, value in _partial_cache_parent_template_v1.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _partial_cache_parent_template_v1.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _partial_cache_parent_template_v1.__dict__:
        function = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = function

WORKER = G / 'adapters/qat_native_marlin_short_CPU_cache_partial_worker_v1.py'
PARENT_PACKET = G / 'reports/launch_qat_native_marlin_short_CPU_cache_partial_parent_v1_CPU_candidate.json'
_partial_parent_validation = validate_manifest_without_writing
_short_cache_validation = FunctionType(_short_cache_validation.__code__.replace(co_consts=tuple(
    value.replace('qat_native_marlin_short_CPU_cache_worker_v1', 'qat_native_marlin_short_CPU_cache_partial_worker_v1')
        if isinstance(value, str) else value for value in _short_cache_validation.__code__.co_consts)), globals())


def validate_manifest_without_writing(manifest):
    manifest['resource_request']['timeout_seconds'] = 1800
    manifest.update(partial_workload=True, selected_original_calls=6,
        selection='first_real_original_call_per_rank', complete_group_backward=False,
        complete_cycle_verified=False, full_K6_speed_qualification=False)
    return {**_partial_parent_validation(manifest), 'partial_workload': True,
        'selected_original_calls': 6, 'complete_group_backward': False,
        'complete_cycle_verified': False, 'full_K6_speed_qualification': False}


if __name__ == '__main__':
    main()
