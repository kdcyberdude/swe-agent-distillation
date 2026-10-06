"""V1 checkpoint bypass with complete cleanup before ownership refusal."""
import ast
import hashlib
from pathlib import Path

_source = Path(__file__).with_name('qat_short_outer_checkpoint_MLP_v1.py')
if hashlib.sha256(_source.read_bytes()).hexdigest() != '71f05a0a4e5448a5a38c2c8e6372b0f2ef944eb8534f03f3073c9ca97ffc7486':
    raise ValueError('Exact preserved V1 checkpoint scope required')
_tree = ast.parse(_source.read_text())
_changes = 0
for _node in ast.walk(_tree):
    if isinstance(_node, ast.For) and ast.unparse(_node.target) == 'mlp' \
            and ast.unparse(_node.iter) == 'mlps' and len(_node.body) == 1 \
            and isinstance(_node.body[0], ast.Delete):
        if ast.unparse(_node.body[0]) != 'del mlp.forward':
            raise ValueError('Original cleanup boundary changed')
        _node.body = ast.parse("if 'forward' in vars(mlp):\n    del mlp.forward").body
        _changes += 1
if _changes != 1:
    raise ValueError('Only one missing-binding cleanup correction permitted')
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())
