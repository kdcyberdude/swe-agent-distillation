"""Exact final native learner prerequisite name; sealed parent V1 is preserved."""
import ast
import inspect
from types import FunctionType

import launch_resum_native_K6_update_parent_v1 as _native_parent_source_v2

for name, value in _native_parent_source_v2.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _native_parent_source_v2.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _native_parent_source_v2.__dict__:
        function = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = function

PARENT_PACKET = G / 'reports/launch_resum_native_K6_update_parent_v2_CPU_candidate.json'
_execution = ast.parse(inspect.getsource(_native_parent_source_v2.execute))
_changes = 0
for node in ast.walk(_execution):
    if isinstance(node, ast.Constant) and node.value == 'natural_policy_parity':
        node.value = 'native_current_values'
        _changes += 1
if _changes != 1:
    raise ValueError('Pinned parent prerequisite name changed')
exec(compile(ast.fix_missing_locations(_execution), __file__, 'exec'), globals())


if __name__ == '__main__':
    main()
