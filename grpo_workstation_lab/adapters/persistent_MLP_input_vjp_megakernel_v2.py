"""Only scope the enabled V1 compile/launch/readback to its operand device."""
import ast
import hashlib
import inspect
from pathlib import Path

import persistent_MLP_input_vjp_megakernel_v1 as previous

previous.require(hashlib.sha256(Path(previous.__file__).read_bytes()).hexdigest() ==
    '8903e3c8e631a285c6328b4ccc4a2e19007ea5e10d53ef4242195fa482cc164a', 'Exact sealed persistent V1 required')
ENABLED_BY_DEFAULT, task_layout = previous.ENABLED_BY_DEFAULT, previous.task_layout
_persistent_pair = previous._persistent_pair
_tree = ast.parse(inspect.getsource(previous.input_vjp_pair))
_function = _tree.body[0]
_boundaries = [i for i, node in enumerate(_function.body) if isinstance(node, ast.Expr)
    and ast.unparse(node).startswith('require(torch.cuda.get_device_capability(device)')]
previous.require(len(_boundaries) == 1, 'Exact original prelaunch hardware boundary required')
_index = _boundaries[0]
_function.body[_index:] = [ast.With(items=[ast.withitem(context_expr=
    ast.parse('torch.cuda.device(device)', mode='eval').body)], body=_function.body[_index:])]
_scope = dict(previous.__dict__)
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), _scope)
input_vjp_pair = _scope['input_vjp_pair']
