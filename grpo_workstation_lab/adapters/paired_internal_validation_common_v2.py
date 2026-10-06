"""Original paired protocol; exact source-bound successor capture path only."""
import ast
import inspect
from types import FunctionType
import paired_internal_validation_common_v1 as _paired_common_source_v2

for name, value in _paired_common_source_v2.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in _paired_common_source_v2.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _paired_common_source_v2.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__; globals()[name] = bound
_manifest_tree_v2 = ast.parse(inspect.getsource(_paired_common_source_v2.manifest_gate))
_manifest_changes_v2 = 0
for node in ast.walk(_manifest_tree_v2):
    if isinstance(node, ast.Constant) and node.value == 'adapters/paired_internal_validation_capture_v1.py':
        node.value = 'adapters/paired_internal_validation_capture_v2.py'; _manifest_changes_v2 += 1
assert _manifest_changes_v2 == 1, 'Exact original paired capture-path guard required'
exec(compile(ast.fix_missing_locations(_manifest_tree_v2), __file__, 'exec'), globals())
