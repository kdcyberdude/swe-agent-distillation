"""Match actual closed JIT pointer alignment in one explicit-stage CPU probe."""
import ast
import hashlib
import inspect
from pathlib import Path
import sys
import offline_compile_persistent_MLP_input_vjp_v1 as original

sys.path.insert(0, str(original.G / 'adapters'))
import persistent_MLP_input_vjp_megakernel_v3 as candidate

tree = ast.parse(inspect.getsource(original.main))
changes = 0
for node in ast.walk(tree):
    if isinstance(node, ast.Assert) and ast.unparse(node.test) == 'candidate._persistent_pair is candidate.previous._persistent_pair':
        node.test.ops = [ast.IsNot()]; changes += 1
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'ASTSource':
        for keyword in node.keywords:
            if keyword.arg == 'attrs': keyword.value = ast.parse('ATTRS', mode='eval').body; changes += 1
    if isinstance(node, ast.Dict):
        keys = [key.value if isinstance(key, ast.Constant) else None for key in node.keys]
        if 'specialization_attrs' in keys:
            node.values[keys.index('specialization_attrs')] = ast.parse('ATTRS', mode='eval').body; changes += 1
        if 'pointer_alignment_specialization_attrs' in keys:
            node.values[keys.index('pointer_alignment_specialization_attrs')] = ast.parse('ATTRS', mode='eval').body; changes += 1
assert changes == 4
source = Path(candidate.__file__)
attrs = {(i,): [['tt.divisibility', 16]] for i in range(9)}
# JSON metadata uses string argument indices; compiler receives tuple indices.
scope = {**original.__dict__, 'candidate': candidate, '__file__': __file__, 'ATTRS': attrs,
    'FIXED': {**original.FIXED, source: hashlib.sha256(source.read_bytes()).hexdigest()}}
def new_json(path, row):
    if isinstance(row, dict):
        row = dict(row)
        if 'inputs' in row:
            row['inputs'] = {**row['inputs'], 'specialization_attrs':
                {str(i[0]): value for i, value in row['inputs']['specialization_attrs'].items()}}
        for key in ('specialization_attrs', 'pointer_alignment_specialization_attrs'):
            if key in row: row[key] = {str(i[0]): value for i, value in row[key].items()}
    original.new_json(path, row)
scope['new_json'] = new_json
exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), scope)
if __name__ == '__main__': scope['main']()
