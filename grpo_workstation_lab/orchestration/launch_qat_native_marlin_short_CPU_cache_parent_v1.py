"""Root-owned one-load cache diagnostic with original V4 backward geometry."""
from types import FunctionType

import launch_exact_prefix_factory25_same_state_parent_v1 as _short_cache_parent_template_v1

for name, value in _short_cache_parent_template_v1.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _short_cache_parent_template_v1.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _short_cache_parent_template_v1.__dict__:
        function = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = function

WORKER = G / 'adapters/qat_native_marlin_short_CPU_cache_worker_v1.py'
PARENT_PACKET = G / 'reports/launch_qat_native_marlin_short_CPU_cache_parent_v1_CPU_candidate.json'
MATH_AUDIT = G / 'reports/qat_native_marlin_short_CPU_cache_source_audit_v1.json'
_short_cache_pin_scan = source_pins


def source_pins():
    pins = _short_cache_pin_scan()
    path = G / 'tests/test_qat_native_marlin_short_CPU_cache_v1.py'
    pins[str(path.relative_to(R))] = p.sha(path)
    return dict(sorted(pins.items()))


def _cache_labels(value):
    if isinstance(value, tuple): return tuple(_cache_labels(item) for item in value)
    if isinstance(value, str):
        return value.replace('exact_prefix_factory25_same_state_worker_v1', 'qat_native_marlin_short_CPU_cache_worker_v1') \
            .replace('effective_V4_baseline_prefix_same_state', 'effective_V4_baseline_short_CPU_cache_same_state') \
            .replace("'prefix'", "'whole_cpu_cache'") if value != 'prefix' else 'whole_cpu_cache'
    return value


_short_cache_validation = FunctionType(validate_manifest_without_writing.__code__.replace(
    co_consts=tuple(_cache_labels(item) for item in validate_manifest_without_writing.__code__.co_consts)), globals())


def validate_manifest_without_writing(manifest):
    manifest['cache_storage_diagnostic'] = True
    return _short_cache_validation(manifest)


if __name__ == '__main__':
    main()
