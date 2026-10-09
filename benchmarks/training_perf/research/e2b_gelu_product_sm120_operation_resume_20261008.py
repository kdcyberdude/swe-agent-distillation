"""Exact source-preserving SM120/device1 adaptation of the GELU forward probe."""
import ast
import hashlib
from pathlib import Path

ORIGINAL = Path(__file__).with_name('e2b_gelu_product_operation_resume_20261008.py')
raw = ORIGINAL.read_bytes()
if hashlib.sha256(raw).hexdigest() != 'edfe9f6331f274b9e2cc85421d531398f9ae5ba2796928a04772cdf123a08197':
    raise ValueError('Original operation worker changed')
tree = ast.parse(raw)
counts = dict(UUID=0, capability=0, physical=0, lease=0)
for node in ast.walk(tree):
    if isinstance(node, ast.Constant) and node.value == 'GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c':
        node.value = 'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'; counts['UUID'] += 1
    if isinstance(node, ast.List) and ast.dump(node) == ast.dump(ast.parse('[8,9]', mode='eval').body):
        node.elts = [ast.Constant(12), ast.Constant(0)]; counts['capability'] += 1
    if isinstance(node, ast.Dict):
        for key, value in zip(node.keys, node.values):
            if isinstance(key, ast.Constant) and key.value == 'physical_GPU' and isinstance(value, ast.Constant) and value.value == 4:
                value.value = 1; counts['physical'] += 1
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'inherited_leases':
        if ast.unparse(node) != 'inherited_leases((4,))': raise ValueError('Original lease call differs')
        node.args[0].elts[0].value = 1; counts['lease'] += 1
if counts != dict(UUID=1, capability=3, physical=2, lease=1):
    raise ValueError('Exact physical-architecture seams differ')
# The old descriptive error strings are retained; protected runtime fields use SM120.
exec(compile(ast.fix_missing_locations(tree), str(ORIGINAL), 'exec'), globals())
