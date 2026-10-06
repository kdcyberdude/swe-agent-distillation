"""Original grounded capture runner with explicit PP1/PP3 geometry validation."""
from types import FunctionType

import fresh_grounded_K6_capture_runner_v1 as source
for name, value in source.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in source.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is source.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound
import native_current_policy_geometry_dispatch_v1 as common

if __name__ == '__main__': main()
