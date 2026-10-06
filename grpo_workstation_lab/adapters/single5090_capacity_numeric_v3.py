"""Balanced16384P+16384T successor; unchanged V2 numeric observer math."""
import ast
import copy

import single5090_capacity_numeric_v2 as _prior

for _name, _value in _prior.__dict__.items():
    if not _name.startswith('__'):
        globals()[_name] = _value

_tree = copy.deepcopy(_prior._tree)
_balanced_edits = {}
for _function in _tree.body:
    if not isinstance(_function, ast.FunctionDef): continue
    _replacements = {
        'request_body': {32759: 16383, 8: 16384},
        'verify_response': {32760: 16384, 8: 16384,
            'Actual exact32760P/8T finite raw HTTP capacity differs': 'Actual exact16384P/16384T finite raw HTTP capacity differs'},
        'record': {256: 16640}}.get(_function.name, {})
    for _node in ast.walk(_function):
        if isinstance(_node, ast.Constant) and _node.value in _replacements:
            _key = str(_node.value)
            _balanced_edits.setdefault(_function.name, {}).setdefault(_key, 0)
            _balanced_edits[_function.name][_key] += 1
            _node.value = _replacements[_node.value]
assert _balanced_edits == {
    'request_body': {'32759': 1, '8': 1},
    'verify_response': {'32760': 2, '8': 4, 'Actual exact32760P/8T finite raw HTTP capacity differs': 1},
    'record': {'256': 1}}
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())


def configure_namespace(identity, gpu):
    import re
    global OUT, UNIT, GPU
    assert type(identity) is str and re.fullmatch(r'SINGLE5090CAPACITYBALANCED[A-Z0-9]{1,40}', identity)
    assert type(gpu) is int and gpu in (0, 1, 5)
    OUT, UNIT, GPU = ROOT / 'grpo_workstation_lab/experiments' / identity, 'grpo-lab-' + identity.lower() + '.service', gpu
