"""Explicit-target V3 compilation with the original raising CPU-only guards."""
import ast
import hashlib
import inspect
from pathlib import Path
import sys
import offline_compile_persistent_MLP_input_vjp_v1 as original

sys.path.insert(0, str(original.G / 'adapters'))
import persistent_MLP_input_vjp_megakernel_v3 as candidate

tree = ast.parse(inspect.getsource(original.main))
changed = 0
for node in ast.walk(tree):
    if isinstance(node, ast.Assert) and ast.unparse(node.test) == 'candidate._persistent_pair is candidate.previous._persistent_pair':
        node.test.ops = [ast.IsNot()]; changed += 1
assert changed == 1
source = Path(candidate.__file__)
scope = {**original.__dict__, 'candidate': candidate, '__file__': __file__,
    'FIXED': {**original.FIXED, source: hashlib.sha256(source.read_bytes()).hexdigest()}}
exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), scope)
if __name__ == '__main__': scope['main']()
