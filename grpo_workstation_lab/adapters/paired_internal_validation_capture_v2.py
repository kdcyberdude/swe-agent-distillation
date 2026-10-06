"""Paired original8GiB frozen runner; reuse reviewed missing-model_path guard."""
from types import FunctionType, SimpleNamespace
import paired_internal_validation_capture_v1 as _paired_capture_source_v2
import paired_internal_validation_common_v2 as v
from fresh_grounded_K6_capture_PP1_three_actor_v3 import adapt_updated_gate

for name, value in _paired_capture_source_v2.__dict__.items():
    if not name.startswith('__') and name != 'v': globals()[name] = value
for name, value in _paired_capture_source_v2.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _paired_capture_source_v2.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__; globals()[name] = bound

run_frozen_entry = FunctionType(source.frozen.run_frozen_entry.__code__,
    {**source.frozen.run_frozen_entry.__globals__, 'adapt_updated_gate': adapt_updated_gate})
run_frozen_entry.__kwdefaults__ = source.frozen.run_frozen_entry.__kwdefaults__
_original_install_capture_v2 = _paired_capture_source_v2.install_capture


def install_capture(binding):
    _original_install_capture_v2(binding)
    source.frozen.capture1.runpy = SimpleNamespace(run_path=run_frozen_entry)


if __name__ == '__main__': main()
