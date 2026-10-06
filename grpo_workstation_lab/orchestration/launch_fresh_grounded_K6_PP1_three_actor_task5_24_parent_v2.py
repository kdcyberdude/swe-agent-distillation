"""Same three-owner K6 pipeline with actual6GiB Docker/214GiB pool bounds."""
import ast
import inspect
from types import FunctionType
import launch_fresh_grounded_K6_PP1_three_actor_task5_24_parent_v1 as _resource_collector_source_v2

for name, value in _resource_collector_source_v2.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in _resource_collector_source_v2.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _resource_collector_source_v2.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__; globals()[name] = bound
import PP1_three_actor_K6_resource214_gate_v1 as gate
import launch_PP1_three_actor_parallel_support_v2 as parent

PACKET = gate.PACKET
ENTRY = LAB / 'adapters/fresh_grounded_K6_group_entry_PP1_three_actor_task5_24_v2.py'
RUNNER = LAB / 'adapters/fresh_grounded_K6_capture_PP1_three_actor_v2.py'

_build_tree_v2 = ast.parse(inspect.getsource(_resource_collector_source_v2.build))
_build_changes_v2 = {'kind': 0, 'ram': 0}
for node in ast.walk(_build_tree_v2):
    if isinstance(node, ast.Constant) and node.value == 'fresh_grounded_PP1_three_actor_K6_parent_v1':
        node.value = 'fresh_grounded_PP1_three_actor_K6_parent_v2'; _build_changes_v2['kind'] += 1
    if isinstance(node, ast.Constant) and type(node.value) is int and node.value == 28:
        node.value = 22; _build_changes_v2['ram'] += 1
assert _build_changes_v2 == {'kind': 1, 'ram': 1}, 'Exact original collector resource boundaries required'
_build_tree_v2.body[0].body.insert(-1, ast.parse("manifest.update(Docker_memory_limit_bytes=6442450944, independent_resource_review=args.resource_review)").body[0])
exec(compile(ast.fix_missing_locations(_build_tree_v2), __file__, 'exec'), globals())

_bounds_tree_v2 = ast.parse(inspect.getsource(single.apply_bounds)); _bounds_changes_v2 = 0
for node in ast.walk(_bounds_tree_v2):
    if isinstance(node, ast.Constant) and type(node.value) is int and node.value == 8589934592:
        node.value = 6442450944; _bounds_changes_v2 += 1
assert _bounds_changes_v2 == 1, 'Exact original Docker receipt publication required'
exec(compile(ast.fix_missing_locations(_bounds_tree_v2), __file__, 'exec'), globals())
_resource_bind_live_v2 = bind_live


def bind_live(manifest, bundle_path):
    gate.resource_review(manifest['independent_resource_review'])
    pins = _resource_bind_live_v2(manifest, bundle_path)
    pins.update(gate.pinned(manifest['independent_resource_review']))
    return pins


_main_tree_v2 = ast.parse(inspect.getsource(_resource_collector_source_v2.main))
_main_changes_v2 = {'options': 0, 'specs': 0, 'ram': 0, 'bounds': 0}
for node in ast.walk(_main_tree_v2):
    if isinstance(node, ast.Tuple) and ast.unparse(node) == "('first-cycle', 'launch-review', 'learner-review', 'single-launch-review')":
        node.elts.append(ast.Constant('resource-review')); _main_changes_v2['options'] += 1
    if isinstance(node, ast.Tuple) and ast.unparse(node) == "('first_cycle', 'launch_review', 'learner_review', 'single_launch_review')":
        node.elts.append(ast.Constant('resource_review')); _main_changes_v2['specs'] += 1
    if isinstance(node, ast.Constant) and type(node.value) is int and node.value == 220:
        node.value = 214; _main_changes_v2['ram'] += 1
    if isinstance(node, ast.Assign) and ast.unparse(node).startswith('bounded = FunctionType(single.apply_bounds.__code__,'):
        node.value = ast.Name(id='apply_bounds', ctx=ast.Load()); _main_changes_v2['bounds'] += 1
assert _main_changes_v2 == {'options': 1, 'specs': 1, 'ram': 1, 'bounds': 1}, 'Exact original collector entry boundaries required'
exec(compile(ast.fix_missing_locations(_main_tree_v2), __file__, 'exec'), globals())

if __name__ == '__main__':
    if sys.argv[1:] == ['--cpu-updated-ready']: print(json.dumps(cpu_updated_ready(json.load(sys.stdin))), flush=True)
    else: main()
