"""Six-rank contiguous-RHS probe with the leaf's exact compiled core globals."""
import ast
import copy
import hashlib
from pathlib import Path
import hardware_roofline_microbench_six_v2 as previous

if hashlib.sha256(Path(previous.__file__).read_bytes()).hexdigest() != '0836d3ea0941174c62de76a8ac13e3bbae46c851f71985ddaaa4b2be6877bead':
    raise ValueError('Exact preserved failed six-V2 source required')
_tree = copy.deepcopy(previous._tree)
_changes = [0, 0]
for _node in ast.walk(_tree):
    if isinstance(_node, ast.Assign) and len(_node.targets) == 1 and isinstance(_node.targets[0], ast.Name) and _node.targets[0].id == '_scope':
        if ast.unparse(_node.value) != "{**vars(original), 'synchronized_timed': synchronized_timed}":
            raise ValueError('Exact failed namespace reconstruction required')
        _node.value = ast.parse("{**original._scope, 'synchronized_timed': synchronized_timed}", mode='eval').body
        _changes[0] += 1
    if isinstance(_node, ast.Constant) and isinstance(_node.value, str) and _node.value in (
            'hardware_roofline_microbench_six_v2', 'hardware_roofline_microbench_six_worker_v2',
            'hardware_roofline_microbench_six_complete_v2'):
        _node.value = _node.value[:-1] + '3'
        _changes[1] += 1
if _changes != [1, 3]:
    raise ValueError('Only effective core namespace and three report-kind changes permitted')
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())
