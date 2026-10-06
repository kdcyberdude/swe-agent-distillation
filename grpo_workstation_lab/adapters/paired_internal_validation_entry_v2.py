"""Original paired waves/attempts/actions with the successor exact runner guard."""
from types import FunctionType
import paired_internal_validation_entry_v1 as _paired_entry_source_v2

for name, value in _paired_entry_source_v2.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in _paired_entry_source_v2.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _paired_entry_source_v2.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__; globals()[name] = bound
import paired_internal_validation_common_v2 as v

if __name__ == '__main__': main()
