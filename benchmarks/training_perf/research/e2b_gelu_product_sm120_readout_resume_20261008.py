"""SM120 target-only adaptation of the unchanged full-byte/TTIR CPU readout."""
import ast
import hashlib
from pathlib import Path

ORIGINAL = Path(__file__).with_name('e2b_gelu_product_readout_v2_resume_20261008.py')
raw = ORIGINAL.read_bytes()
if hashlib.sha256(raw).hexdigest() != '6848fd119cb24da0c2b1aed9e951374c41aa93192aa3dfae9b1f1792164b528d':
    raise ValueError('Original independent readout changed')
tree = ast.parse(raw); counts = dict(import_scope=0, queue_physical=0, runtime_physical=0, capability=0, memory_key=0, lease_scope=0)
for node in ast.walk(tree):
    if isinstance(node, ast.ImportFrom) and node.module == 'e2b_gelu_product_operation_resume_20261008':
        node.module = 'e2b_gelu_product_sm120_operation_resume_20261008'; counts['import_scope'] += 1
    if isinstance(node, ast.List) and ast.dump(node) == ast.dump(ast.parse('[4]', mode='eval').body):
        node.elts[0].value = 1; counts['queue_physical'] += 1
    if isinstance(node, ast.List) and ast.dump(node) == ast.dump(ast.parse('[8,9]', mode='eval').body):
        node.elts = [ast.Constant(12), ast.Constant(0)]; counts['capability'] += 1
    if isinstance(node, ast.Compare) and ast.unparse(node.left) == "runtime['physical_GPU']":
        if ast.unparse(node) != "runtime['physical_GPU'] == 4": raise ValueError('Original runtime device guard differs')
        node.comparators[0].value = 1; counts['runtime_physical'] += 1
    if isinstance(node, ast.Dict) and ast.unparse(node) == "{'4': 3072}":
        node.keys[0].value = '1'; counts['memory_key'] += 1
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith('Actual runtime exports two held descriptor numbers'):
        if node.value.count('physical GPU4/UUID') != 1: raise ValueError('Original lease scope changed')
        node.value = node.value.replace('physical GPU4/UUID', 'physical GPU1/UUID'); counts['lease_scope'] += 1
if counts != dict(import_scope=1, queue_physical=1, runtime_physical=1, capability=1, memory_key=1, lease_scope=1):
    raise ValueError('Exact readout target seams differ')
exec(compile(ast.fix_missing_locations(tree), str(ORIGINAL), 'exec'), globals())
