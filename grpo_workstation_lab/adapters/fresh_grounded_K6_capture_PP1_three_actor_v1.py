"""Original capture, with the exact owner selected by its original attempt."""
import ast
import inspect
from types import FunctionType

import fresh_grounded_K6_capture_PP1_v1 as source
for name, value in source.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in source.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is source.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__; globals()[name] = bound
import PP1_three_actor_binding_v1 as multi

_tree = ast.parse(inspect.getsource(source.main))
_count = 0
for node in ast.walk(_tree):
    if isinstance(node, ast.Assign) and ast.unparse(node) == "binding = common.validate_binding(manifest['binding'])":
        node.value = ast.parse("multi.validate_bundle(manifest['actor_binding_bundle'])", mode='eval').body
        _count += 1
# Selection follows the unchanged unique output/argv match and precedes service checks.
_main = _tree.body[0]
_insert = next(index for index, node in enumerate(_main.body)
    if isinstance(node, ast.Expr) and ast.unparse(node).startswith("common.service_gate(binding, 'acting')"))
_main.body.insert(_insert, ast.parse("binding = multi.attempt_binding(manifest['actor_binding_bundle'], matching[0]['attempt_index'])").body[0])
common.require(_count == 1, 'Exact original capture binding boundary required')
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())

if __name__ == '__main__': main()
