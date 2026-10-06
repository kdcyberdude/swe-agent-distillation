"""Same independent current scorer, with exact root-pinned nonzero policy metadata."""
import ast
import inspect
from types import FunctionType

import native_current_head_capture_v1 as _previous_head
import native_current_head_adapter_contract_v1 as contract

for name, value in _previous_head.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _previous_head.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _previous_head.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound


def admission():
    manifest, artifact = contract.admission(__file__)
    contract.export_identity(manifest)
    return manifest, artifact


_tree = ast.parse(inspect.getsource(_previous_head.observe_native_call))
_changes = 0
for node in ast.walk(_tree):
    if isinstance(node, ast.Dict):
        for index, key in enumerate(node.keys):
            if isinstance(key, ast.Constant) and key.value == 'policy_version' and isinstance(node.values[index], ast.Constant):
                node.values[index] = ast.parse("_manifest['current_head_capture']['policy_version']", mode='eval').body
                _changes += 1
source.require(_changes == 1, 'Exactly one updated policy-version metadata substitution required')
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())
