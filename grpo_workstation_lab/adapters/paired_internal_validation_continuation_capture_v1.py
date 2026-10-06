"""Original 8GiB paired capture, bound to the exact continuation manifest."""
from types import FunctionType
import paired_internal_validation_capture_v2 as original
import paired_internal_validation_continuation_common_v1 as v

for _name, _value in original.__dict__.items():
    if not _name.startswith('__') and _name != 'v': globals()[_name] = _value
main = FunctionType(original.main.__code__, {**original.main.__globals__, 'v': v})

if __name__ == '__main__': main()
