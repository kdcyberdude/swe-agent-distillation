"""DISABLED V4: only permit up to four original persistent workers per SM."""
import ast
import copy
import hashlib
from pathlib import Path

import persistent_MLP_input_vjp_megakernel_v2 as previous

previous.previous.require(hashlib.sha256(Path(previous.__file__).read_bytes()).hexdigest() ==
    '5eadcb63f31dfc2b5d7e0da2111a940ef610aa55a404f6cafdf575eaf5c1f2d9', 'Exact sealed persistent V2 required')
ENABLED_BY_DEFAULT, task_layout = previous.ENABLED_BY_DEFAULT, previous.task_layout
_persistent_pair = previous._persistent_pair
_tree = copy.deepcopy(previous._tree)
_changed = 0
for _node in ast.walk(_tree):
    if isinstance(_node, ast.Assign) and len(_node.targets) == 1 and isinstance(_node.targets[0], ast.Name) and _node.targets[0].id == 'workers':
        previous.previous.require(ast.unparse(_node.value) == "min(properties.multi_processor_count, layout['tiles'])",
            'Exact original worker-count boundary required')
        _node.value.args[0] = ast.BinOp(left=ast.Constant(4), op=ast.Mult(), right=_node.value.args[0])
        _changed += 1
previous.previous.require(_changed == 1, 'Only one worker-count change required')
_scope = {**previous.input_vjp_pair.__globals__, '_persistent_pair': _persistent_pair}
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), _scope)
input_vjp_pair = _scope['input_vjp_pair']
