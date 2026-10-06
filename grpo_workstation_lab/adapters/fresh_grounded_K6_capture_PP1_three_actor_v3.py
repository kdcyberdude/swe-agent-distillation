"""Retain every updated-policy check; absent model_path uses actual server argv."""
import ast
import inspect
from types import FunctionType, SimpleNamespace
import fresh_grounded_K6_capture_PP1_three_actor_v2 as _validator_capture_source_v3

for name, value in _validator_capture_source_v3.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in _validator_capture_source_v3.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _validator_capture_source_v3.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__; globals()[name] = bound

_adapter_tree_v3 = ast.parse(inspect.getsource(frozen.adapt_updated_gate))
# Insert the complete guard block immediately after the original AST parse.
_adapter_tree_v3.body[0].body[2:2] = ast.parse("""
model_path_changes = 0
for node in ast.walk(tree):
    if isinstance(node, ast.Call) and ast.unparse(node) == "config.get('model_path', '')":
        node.args[1] = ast.parse('argv[2]', mode='eval').body
        model_path_changes += 1
if model_path_changes != 1:
    raise ValueError('Exact original optional model_path boundary required')
""").body
_adapter_namespace_v3 = dict(frozen.__dict__)
exec(compile(ast.fix_missing_locations(_adapter_tree_v3), __file__, 'exec'), _adapter_namespace_v3)
adapt_updated_gate = _adapter_namespace_v3['adapt_updated_gate']
run_frozen_entry = FunctionType(_validator_capture_source_v3.run_frozen_entry.__code__,
    {**_validator_capture_source_v3.run_frozen_entry.__globals__, 'adapt_updated_gate': adapt_updated_gate})
run_frozen_entry.__kwdefaults__ = _validator_capture_source_v3.run_frozen_entry.__kwdefaults__
_original_install_capture_v3 = _validator_capture_source_v3.install_capture


def install_capture(binding):
    _original_install_capture_v3(binding)
    frozen.capture1.runpy = SimpleNamespace(run_path=run_frozen_entry)


if __name__ == '__main__': main()
