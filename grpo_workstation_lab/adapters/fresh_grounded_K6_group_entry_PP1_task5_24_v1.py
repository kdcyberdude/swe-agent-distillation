"""Same #5/24-call grounded K6 validation with explicit PP1 native joins."""
from types import FunctionType

import fresh_grounded_K6_group_entry_task5_24_v1 as source
for name, value in source.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in source.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is source.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound
import native_current_policy_geometry_dispatch_v1 as c

if __name__ == '__main__': main()
