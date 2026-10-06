"""Original PP1 math/capacity controls; explicit V6 export/source namespace."""
import ast
import copy
import inspect
from types import FunctionType
import single5090_native_policy_actor_parent_v2 as source
for name, value in source.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in source.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is source.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__; globals()[name] = bound
import single5090_native_policy_export_reader_v3 as updated
import PP1_three_actor_K6_gate_v1 as gate
PACKET = gate.PACKET
# The original worker's eight-check packet belongs to the sealed one-owner path.
_worker_tree_v3 = ast.parse(inspect.getsource(source._actor_worker))
_worker_tree_v3.body[0].name = '_actor_worker'
_checks_v3 = 0
for node in ast.walk(_worker_tree_v3):
    if isinstance(node, ast.Compare) and ast.unparse(node) == "load(PACKET)['CPU_checks_passed'] == 8":
        node.comparators[0] = ast.Constant(11); _checks_v3 += 1
assert _checks_v3 == 1, 'Exact original worker packet count boundary required'
exec(compile(ast.fix_missing_locations(_worker_tree_v3), __file__, 'exec'), globals())
_tree_v3 = copy.deepcopy(source._tree)
exec(compile(ast.fix_missing_locations(_tree_v3), __file__, 'exec'), globals())

if __name__ == '__main__': main()
