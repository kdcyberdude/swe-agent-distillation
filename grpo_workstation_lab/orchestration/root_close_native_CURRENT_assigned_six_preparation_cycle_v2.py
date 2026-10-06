"""Namespace-only assigned-six closure successor; original V1 guards retained."""
from types import FunctionType, SimpleNamespace
import root_close_native_CURRENT_assigned_six_preparation_cycle_v1 as __source

globals().update({name: value for name, value in vars(__source).items()
                  if not name.startswith('__')})
for _private in ('__heterogeneous_close_source', '__outer_close_source', '__close_original'):
    globals()[_private] = vars(__source)[_private]
import native_CURRENT_assigned_six_preparation_runtime_v2 as assigned
import native_CURRENT_assigned_six_preparation_parent_support_v3 as support
for _name, _value in vars(__source).items():
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(__source):
        _successor_function = FunctionType(_value.__code__, globals(), _value.__name__,
                                          _value.__defaults__, _value.__closure__)
        _successor_function.__kwdefaults__ = _value.__kwdefaults__
        globals()[_name] = _successor_function
eight = SimpleNamespace(**{**vars(__source.eight), 'IDENT': assigned.IDENT,
                            'source_gate': assigned.assigned_source_gate})
IDENTITIES = {assigned.IDENT: 'candidate'}
# This saved guard has its own namespace, rather than V1 module globals.
_ready_namespace = {**assigned.ready_gate.__globals__, 'require': require,
                    'checked': checked, 'sha': sha}
closed_ready_gate = FunctionType(__source.closed_ready_gate.__code__, _ready_namespace,
    __source.closed_ready_gate.__name__, __source.closed_ready_gate.__defaults__,
    __source.closed_ready_gate.__closure__)
closed_ready_gate.__kwdefaults__ = __source.closed_ready_gate.__kwdefaults__

if __name__ == '__main__': main()
