"""Original ownership/preflight with the reviewed214GiB resource successor."""
import ast
import copy
import inspect
from types import FunctionType, ModuleType
import launch_PP1_three_actor_parallel_support_v1 as _resource_support_source_v2

for name, value in _resource_support_source_v2.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in _resource_support_source_v2.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _resource_support_source_v2.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__; globals()[name] = bound
import lease_run_PP1_three_actor_v2 as lease

parent = ModuleType('PP1_three_actor_owned_parent_v2')
parent.__dict__.update(_resource_support_source_v2.parent.__dict__)
parent.lease = lease
for name, value in _resource_support_source_v2.parent.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _resource_support_source_v2.parent.__dict__:
        bound = FunctionType(value.__code__, parent.__dict__, value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__; parent.__dict__[name] = bound
_owned_tree_v2 = ast.parse(inspect.getsource(_resource_support_source_v2.source.parent.launch_owned))
_owned_changes_v2 = 0
for node in ast.walk(_owned_tree_v2):
    if isinstance(node, ast.Constant) and node.value == 'orchestration/lease_run_parallel_v1.py':
        node.value = 'orchestration/lease_run_PP1_three_actor_v2.py'; _owned_changes_v2 += 1
assert _owned_changes_v2 == 1, 'Original owned launch subprocess boundary required'
exec(compile(ast.fix_missing_locations(_owned_tree_v2), __file__, 'exec'), parent.__dict__)

_resource_preflight_tree_v2 = copy.deepcopy(_resource_support_source_v2._tree)
_resource_preflight_changes_v2 = 0
for node in ast.walk(_resource_preflight_tree_v2):
    if isinstance(node, ast.Constant) and type(node.value) is int and node.value == 220:
        node.value = 214; _resource_preflight_changes_v2 += 1
assert _resource_preflight_changes_v2 == 1, 'Exact original pool ceiling required'
exec(compile(ast.fix_missing_locations(_resource_preflight_tree_v2), __file__, 'exec'), globals())
