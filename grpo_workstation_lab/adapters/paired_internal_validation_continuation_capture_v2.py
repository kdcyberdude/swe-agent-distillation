"""Original raw paired capture; exact dynamic-budget continuation guard only."""
from types import FunctionType
import paired_internal_validation_continuation_capture_v1 as _continuation_capture_source
import paired_internal_validation_continuation_common_v2 as v
globals().update({name: value for name, value in vars(_continuation_capture_source).items() if not name.startswith('__') and name != 'v'})
main = FunctionType(_continuation_capture_source.main.__code__, {**_continuation_capture_source.main.__globals__, 'v': v})
if __name__ == '__main__': main()
