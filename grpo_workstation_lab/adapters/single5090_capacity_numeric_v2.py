"""Namespace-only successor of the unchanged V1 numeric capacity observer."""
import ast
import hashlib
from pathlib import Path

_source = Path(__file__).with_name('single5090_capacity_numeric_v1.py')
assert hashlib.sha256(_source.read_bytes()).hexdigest() == 'b8168909b125212c55f715bda923690777d6f136535ee481915e46f10c6b89d4'
_tree = ast.parse(_source.read_text())
_edits = {'artifact': 0, 'unit': 0, 'observed_gpu': 0, 'startup_gpu': 0}
for _node in ast.walk(_tree):
    if isinstance(_node, ast.Assign) and len(_node.targets) == 1 and isinstance(_node.targets[0], ast.Name):
        if _node.targets[0].id in ('OUT', 'UNIT'):
            _edits['artifact' if _node.targets[0].id == 'OUT' else 'unit'] += 1
            _node.value = ast.Constant(value=None)
    if isinstance(_node, ast.Dict):
        for _index, _key in enumerate(_node.keys):
            if isinstance(_key, ast.Constant) and _key.value == 'physical_gpu_index':
                assert ast.unparse(_node.values[_index]) == '1'
                _node.values[_index] = ast.Name(id='GPU', ctx=ast.Load())
                _edits['observed_gpu'] += 1
    if isinstance(_node, ast.Compare) and ast.unparse(_node) == "os.environ.get('CUDA_VISIBLE_DEVICES') != '1'":
        _node.comparators[0] = ast.Call(func=ast.Name(id='str', ctx=ast.Load()), args=[ast.Name(id='GPU', ctx=ast.Load())], keywords=[])
        _edits['startup_gpu'] += 1
assert _edits == {'artifact': 1, 'unit': 1, 'observed_gpu': 1, 'startup_gpu': 1}
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())
GPU = None


def configure_namespace(identity, gpu):
    import re
    global OUT, UNIT, GPU
    assert type(identity) is str and re.fullmatch(r'SINGLE5090CAPACITY[A-Z0-9]{1,48}', identity)
    assert type(gpu) is int and gpu in (0, 1, 5)
    OUT, UNIT, GPU = ROOT / 'grpo_workstation_lab/experiments' / identity, 'grpo-lab-' + identity.lower() + '.service', gpu
