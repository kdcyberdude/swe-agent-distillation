"""Unchanged assigned startup parent with original OMP/MKL4 support admission."""
from types import FunctionType
import launch_native_CURRENT_assigned_six_preparation_parent_v1 as __source

globals().update({name: value for name, value in vars(__source).items() if not name.startswith('__')})
for _private in ('__parent_source', '__heterogeneous_parent_source', '__outer_parent_source',
        '__eight_parent_source', '__environment_source_v5'):
    globals()[_private] = vars(__source)[_private]
import native_CURRENT_assigned_six_preparation_parent_support_v2 as support
for _name, _value in vars(__source).items():
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(__source):
        _bound = FunctionType(_value.__code__, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__; globals()[_name] = _bound

if __name__ == '__main__': main()
