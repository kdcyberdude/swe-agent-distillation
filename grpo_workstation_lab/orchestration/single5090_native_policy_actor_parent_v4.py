"""V3 actor unchanged; its launch entry accepts the actual eleven-check packet."""
import ast
import copy
from types import FunctionType
import single5090_native_policy_actor_parent_v3 as _actor_source_v4

for name, value in _actor_source_v4.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in _actor_source_v4.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _actor_source_v4.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__; globals()[name] = bound

_tree_v4 = copy.deepcopy(_actor_source_v4._tree_v3)
_checks_v4 = 0
for node in ast.walk(_tree_v4):
    if isinstance(node, ast.Compare) and ast.unparse(node) == "packet['CPU_checks_passed'] == 8":
        node.comparators[0] = ast.Constant(11); _checks_v4 += 1
assert _checks_v4 == 1, 'Exact original launch packet count boundary required'
exec(compile(ast.fix_missing_locations(_tree_v4), __file__, 'exec'), globals())

if __name__ == '__main__': main()
