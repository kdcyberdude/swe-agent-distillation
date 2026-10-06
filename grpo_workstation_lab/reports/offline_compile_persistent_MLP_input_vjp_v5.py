"""Only change the original guarded offline entry to the same-CTA kernel."""
import ast
import inspect
from pathlib import Path
import offline_compile_persistent_MLP_input_vjp_v1 as original
import persistent_MLP_input_vjp_megakernel_v5 as candidate

tree = ast.parse(inspect.getsource(original.main))
changes = 0
for node in ast.walk(tree):
    if isinstance(node, ast.Compare) and ast.unparse(node) == 'candidate._persistent_pair is candidate.previous._persistent_pair':
        node.ops[0] = ast.IsNot(); changes += 1
    if isinstance(node, ast.Dict):
        keys = [key.value if isinstance(key, ast.Constant) else None for key in node.keys]
        for key in ('specialization_attrs', 'pointer_alignment_specialization_attrs'):
            if key in keys:
                node.values[keys.index(key)] = ast.Name('ATTRS', ast.Load()); changes += 1
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'ASTSource':
        for keyword in node.keywords:
            if keyword.arg == 'attrs': keyword.value = ast.Name('ATTRS', ast.Load()); changes += 1
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        if node.value == 'persistent_MLP_input_vjp_explicit_target_OFFLINE_compile_v1':
            node.value = 'persistent_MLP_input_vjp_same_CTA_explicit_target_OFFLINE_compile_v1'
        if node.value.startswith('Explicit-target conservative offline artifacts;'):
            node.value = 'Exact explicit sm89/sm120 targets with all nine closed-JIT pointer divisibility16 attributes; no driver, loaded handles, CUDA storage, runtime residency, equality or timing proof.'
assert changes == 4


def new_json(path, row):
    row = dict(row)
    if 'inputs' in row:
        row['inputs'] = {**row['inputs'], 'specialization_attrs':
            {str(i[0]): value for i, value in row['inputs']['specialization_attrs'].items()}}
    for key in ('specialization_attrs', 'pointer_alignment_specialization_attrs'):
        if key in row: row[key] = {str(i[0]): value for i, value in row[key].items()}
    original.new_json(path, row)


scope = {**original.__dict__, '__file__': __file__, 'candidate': candidate, 'new_json': new_json,
    'FIXED': {**original.FIXED, Path(candidate.__file__): original.sha(candidate.__file__)},
    'ATTRS': {(i,): [['tt.divisibility', 16]] for i in range(9)}}
exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), scope)
if __name__ == '__main__': scope['main']()
