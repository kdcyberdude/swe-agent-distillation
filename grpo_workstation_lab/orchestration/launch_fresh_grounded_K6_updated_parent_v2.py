"""Separate six training-group iterations from actual nonzero optimizer updates."""
import ast
import inspect
from types import FunctionType

import launch_fresh_grounded_K6_updated_parent_v1 as _semantics_source_v2

for name, value in _semantics_source_v2.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _semantics_source_v2.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _semantics_source_v2.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound

PACKET = LAB / 'reports/fresh_grounded_K6_updated_collector_v2_CPU_candidate.json'
_semantics_build_v2 = build
_semantics_source_pins_v2 = source_pins


def build(args, binding):
    manifest = _semantics_build_v2(args, binding)
    manifest.update(training_iteration=args.iteration, optimizer_updates_counted_separately=True,
        zero_variance_iteration_preserves_policy_checkpoint=True)
    return manifest


_tree = ast.parse(inspect.getsource(_semantics_source_v2.cpu_updated_ready))
_changed = 0
for node in ast.walk(_tree):
    if isinstance(node, ast.Compare) and ast.unparse(node) == "identity['updates_completed'] == manifest['iteration'] - 1":
        node.left = ast.Constant(0)
        node.ops = [ast.Lt(), ast.LtE()]
        node.comparators = [ast.parse("identity['updates_completed']", mode='eval').body,
            ast.parse("manifest['iteration'] - 1", mode='eval').body]
        _changed += 1
    if isinstance(node, ast.Return) and isinstance(node.value, ast.Dict):
        for key, value in {'verified_optimizer_updates': "identity['updates_completed']",
            'training_iteration': "manifest['iteration']", 'zero_variance_iterations_permitted': 'True'}.items():
            node.value.keys.append(ast.Constant(key))
            node.value.values.append(ast.parse(value, mode='eval').body)
if _changed != 1:
    raise ValueError('Exact updated-policy history gate changed')
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())


def source_pins():
    pins = _semantics_source_pins_v2()
    for path in (Path(__file__), LAB / 'tests/test_fresh_grounded_K6_updated_collector_v2.py'):
        pins[str(path.relative_to(ROOT))] = c.sha(path)
    return dict(sorted(pins.items()))


if __name__ == '__main__':
    if sys.argv[1:] == ['--cpu-updated-ready']:
        print(json.dumps(cpu_updated_ready(json.load(sys.stdin))), flush=True)
    else:
        main()
