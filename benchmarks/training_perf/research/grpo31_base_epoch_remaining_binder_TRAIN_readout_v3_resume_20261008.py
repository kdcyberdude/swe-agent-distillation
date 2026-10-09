"""Append-only earned attempt/range plan routes for frozen original CURRENT CPU body."""
import ast
import hashlib
from pathlib import Path
from types import FunctionType

import grpo31_base_epoch_remaining_binder_TRAIN_readout_v2_resume_20261008 as prior

if hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest() != '01f10830495270d8eeb221e4785eda912e77c9cdd5b31b9a351e28b6bc4dbb54':
    raise ValueError('Frozen strict TRAIN CPU source changed')
HERE = prior.HERE
ROOT = prior.ROOT
supervisor = prior.supervisor
prepared = prior.prepared
CHUNK_CALLS = prior.CHUNK_CALLS
FORBIDDEN = prior.FORBIDDEN
audit = prior.audit
export_chunk = prior.export_chunk
join_chunks = prior.join_chunks


def actual_path(spec, mode, epoch):
    prefix = supervisor.names(epoch)
    if mode == 'audit': suffix = '-readout-audit'
    else:
        index = spec['attempt_index']
        if type(index) is not int or not 0 <= index < 6: raise ValueError('Actual earned original attempt index required')
        suffix = '-readout-' + mode + '-attempt' + str(index)
        if mode == 'chunk':
            start = spec['call_start']; count = spec['call_count']
            if type(start) is not int or not 0 <= start < 60 or start % CHUNK_CALLS or type(count) is not int or not 1 <= count <= CHUNK_CALLS:
                raise ValueError('Exact bounded original earned CURRENT range required')
            suffix += '-calls' + str(start)
    return HERE / (prefix + suffix + '-admitted-plan-v4.json')


_tree = ast.parse(Path(prior.prior.__file__).read_text())
_function = next(node for node in _tree.body if isinstance(node, ast.FunctionDef) and node.name == 'admission')
SEAMS = {'held': 0, 'earned_route': 0}
for _node in ast.walk(_function):
    if isinstance(_node, ast.Constant) and _node.value == '-preparation-v1.json':
        _node.value = '-preparation-v3.json'; SEAMS['held'] += 1
    if isinstance(_node, ast.Assign) and ast.unparse(_node).startswith("expected = HERE / (prefix + '-readout-'"):
        _node.value = ast.parse('actual_path(spec, mode, epoch)', mode='eval').body; SEAMS['earned_route'] += 1
if SEAMS != {'held': 1, 'earned_route': 1}: raise ValueError('Exactly two append-only earned CPU path seams required')
_globals = dict(prior.admission.__globals__, actual_path=actual_path)
exec(compile(ast.fix_missing_locations(ast.Module(body=[_function], type_ignores=[])), __file__, 'exec'), _globals)
admission = _globals['admission']


def main():
    namespace = dict(prior.prior.main.__globals__, prepared=prepared, admission=admission)
    function = FunctionType(prior.prior.main.__code__, namespace, prior.prior.main.__name__, prior.prior.main.__defaults__, prior.prior.main.__closure__)
    function.__kwdefaults__ = prior.prior.main.__kwdefaults__
    return function()


if __name__ == '__main__': main()
