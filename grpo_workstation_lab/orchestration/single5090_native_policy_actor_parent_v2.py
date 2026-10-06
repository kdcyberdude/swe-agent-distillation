"""Original PP1 actor controls with explicit V5 reader and independent review."""
import ast
import inspect
from types import FunctionType

import single5090_native_policy_actor_parent_v1 as _actor_source_v2
for name, value in _actor_source_v2.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in _actor_source_v2.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _actor_source_v2.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound
import single5090_native_policy_export_reader_v2 as updated
import single5090_native_K6_launch_chain_gate_v1 as gate

PACKET = gate.PACKET
_actor_pins, _actor_worker = source_pins, worker


def source_pins():
    pins = _actor_pins()
    pins.update(gate.source_pins())
    for path in (Path(_actor_source_v2.__file__), Path(updated.__file__), Path(__file__)):
        pins[str(path.relative_to(ROOT))] = sha(path)
    return pins


def worker(path):
    manifest = load(path)
    gate.current_model()
    review = manifest['independent_launch_review']
    gate.launch_review(review)
    assert all(manifest['source_sha256'].get(p) == h for p, h in gate.pinned(review).items())
    return _actor_worker(path)


_tree = ast.parse(inspect.getsource(_actor_source_v2.main))
_insertions = 0
for index, node in enumerate(_tree.body[0].body):
    if isinstance(node, ast.Assign) and ast.unparse(node).startswith('args = parser.parse_args('):
        _tree.body[0].body[index:index] = ast.parse("parser.add_argument('--independent-review', type=Path)\nparser.add_argument('--independent-review-sha')").body
        break
for index, node in enumerate(_tree.body[0].body):
    if isinstance(node, ast.Assign) and ast.unparse(node).startswith('resources = parent.resource_preflight('):
        _tree.body[0].body[index:index] = ast.parse("gate.current_model()\nreview = spec(args.independent_review, args.independent_review_sha)\ngate.launch_review(review)\nmanifest['independent_launch_review'] = review\nmanifest['source_sha256'].update(gate.pinned(review))").body
        _insertions += 1
        break
assert _insertions == 1, 'Exact original PP1 launch boundary required'
_capacity_namespace_v2 = 0
for node in ast.walk(_tree):
    if isinstance(node, ast.Dict):
        for index, key in enumerate(node.keys):
            if isinstance(key, ast.Constant) and key.value == 'actual_capacity_gpu_indices_current_probe_supports':
                assert ast.unparse(node.values[index]) == '[1]'
                node.values[index] = ast.List(elts=[ast.Constant(gpu) for gpu in (0, 1, 5)], ctx=ast.Load())
                _capacity_namespace_v2 += 1
assert _capacity_namespace_v2 == 1, 'Exact current capacity namespace status field required'
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())

if __name__ == '__main__': main()
