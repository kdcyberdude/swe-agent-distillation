"""Same one coarse tile with exact closed JIT pointer-divisibility attributes."""
import ast
import inspect
import offline_compile_persistent_MLP_input_vjp_v1 as original

tree = ast.parse(inspect.getsource(original.main))
changes = 0
for node in ast.walk(tree):
    if isinstance(node, ast.Dict):
        keys = [key.value if isinstance(key, ast.Constant) else None for key in node.keys]
        if keys == ['M', 'N', 'K', 'BM', 'BN', 'BK', 'POLL_LIMIT']:
            assert node.values[3].value == 32 and node.values[4].value == 64
            node.values[3].value, node.values[4].value = 64, 128; changes += 1
        if 'rows' in keys:
            node.values[keys.index('rows')].elts = [ast.Constant(1024)]; changes += 1
        if 'specialization_attrs' in keys:
            node.values[keys.index('specialization_attrs')] = ast.Name('ATTRS', ast.Load()); changes += 1
        if 'pointer_alignment_specialization_attrs' in keys:
            node.values[keys.index('pointer_alignment_specialization_attrs')] = ast.Name('ATTRS', ast.Load()); changes += 1
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'ASTSource':
        for keyword in node.keywords:
            if keyword.arg == 'attrs': keyword.value = ast.Name('ATTRS', ast.Load()); changes += 1
assert changes == 5
def new_json(path, row):
    row = dict(row)
    if 'inputs' in row:
        row['inputs'] = {**row['inputs'], 'specialization_attrs':
            {str(i[0]): value for i, value in row['inputs']['specialization_attrs'].items()}}
    for key in ('specialization_attrs', 'pointer_alignment_specialization_attrs'):
        if key in row: row[key] = {str(i[0]): value for i, value in row[key].items()}
    original.new_json(path, row)
scope = {**original.__dict__, '__file__': __file__, 'new_json': new_json,
    'ATTRS': {(i,): [['tt.divisibility', 16]] for i in range(9)}}
exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), scope)
if __name__ == '__main__': scope['main']()
