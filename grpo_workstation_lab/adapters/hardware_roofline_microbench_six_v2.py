"""Exact six-rank timing/coordinator with the corrected contiguous-RHS leaf."""
import ast
import hashlib
from pathlib import Path

_source = Path(__file__).with_name('hardware_roofline_microbench_six_v1.py')
if hashlib.sha256(_source.read_bytes()).hexdigest() != '8de0438d1e210eb2a425f3a3524fa45dafa00217cfd565314f09c61f51f17d5b':
    raise ValueError('Exact sealed six-rank timing source required')
_tree = ast.parse(_source.read_text())
_changes = [0, 0, 0, 0]
for _node in ast.walk(_tree):
    if isinstance(_node, ast.Import):
        for _alias in _node.names:
            if _alias.name == 'hardware_roofline_microbench_v1':
                _alias.name = 'hardware_roofline_microbench_v2'
                _changes[0] += 1
    if isinstance(_node, ast.Assign) and len(_node.targets) == 1 and isinstance(_node.targets[0], ast.Name):
        if _node.targets[0].id == 'ORIGINAL_SHA':
            _node.value = ast.Constant(value='6aafb654d7b000957e4738bd231df53101a0d7afbd78ea9c13fe9d2ba2794f12')
            _changes[1] += 1
        if _node.targets[0].id == '_original_measure':
            _node.value = ast.parse('original._measure_tree', mode='eval').body
            _changes[2] += 1
    if isinstance(_node, ast.Constant) and isinstance(_node.value, str) and _node.value in (
            'hardware_roofline_microbench_six_v1', 'hardware_roofline_microbench_six_worker_v1',
            'hardware_roofline_microbench_six_complete_v1'):
        _node.value = _node.value[:-1] + '2'
        _changes[3] += 1
if _changes != [1, 1, 1, 3]:
    raise ValueError('Only exact leaf import/pin/tree and three result-kind changes permitted')
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())
