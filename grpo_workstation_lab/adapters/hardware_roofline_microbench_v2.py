"""Original synthetic leaf with contiguous [K,N] RHS, matching dense input VJP."""
import ast
import copy
import hashlib
from pathlib import Path
import types
import hardware_roofline_microbench_v1 as previous

COPY_BYTES, DEVICE_CAP_BYTES, GEMM_SHAPES = previous.COPY_BYTES, previous.DEVICE_CAP_BYTES, previous.GEMM_SHAPES

if hashlib.sha256(Path(previous.__file__).read_bytes()).hexdigest() != '39780a4fe885f26800b6749691e8dfc88b40716a6d9e89ef1215b74a62649d2b':
    raise ValueError('Exact sealed original synthetic leaf required')
_original_measure = next(x for x in ast.parse(Path(previous.__file__).read_text()).body
    if isinstance(x, ast.FunctionDef) and x.name == 'measure')
_measure_tree = copy.deepcopy(_original_measure)
_changes = [0, 0]
for node in ast.walk(_measure_tree):
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'weight':
        if ast.unparse(node.value.args[0]) != '(n, k)':
            raise ValueError('Original synthetic weight shape required')
        node.value.args[0] = ast.parse('(k, n)', mode='eval').body
        _changes[0] += 1
    if isinstance(node, ast.Call) and ast.unparse(node.func) == 'torch.mm':
        if ast.unparse(node.args[1]) != 'weight.t()':
            raise ValueError('Original synthetic transposed RHS required')
        node.args[1] = ast.Name(id='weight', ctx=ast.Load())
        _changes[1] += 1
if _changes != [1, 1]:
    raise ValueError('Exactly allocation and RHS-call changes required')

def plan():
    return {**previous.plan(), 'kind': 'hardware_roofline_microbench_v2',
        'BF16_RHS_shape': '[K,N]', 'BF16_RHS_stride': '[N,1]',
        'BF16_RHS_is_contiguous': True, 'actual_MLP_VJP_operand_layout_matched': True}

_scope = {**vars(previous), 'plan': plan}
exec(compile(ast.fix_missing_locations(ast.Module(body=[_measure_tree], type_ignores=[])), __file__, 'exec'), _scope)
measure = _scope['measure']
main = types.FunctionType(previous.main.__code__, {**vars(previous), 'measure': measure, 'plan': plan},
    previous.main.__name__, previous.main.__defaults__)

if __name__ == '__main__':
    main()
