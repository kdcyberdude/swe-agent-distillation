"""Exact epoch0 actual-manifest flags; original TRAIN arithmetic and guards retained."""
import ast
import copy
import hashlib
from pathlib import Path
from types import FunctionType

import grpo31_TRAIN7_readout_v3_resume_20261008 as prior

if hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest()!='2719ae8f4dac6d647976a8ed7609092e8fb6456ffb7eead3311c2efeb4b96a84':
    raise ValueError('Frozen task7 original reader changed')
HERE=prior.HERE
ROOT=prior.ROOT
supervisor=prior.supervisor
CHUNK_CALLS=prior.CHUNK_CALLS
FORBIDDEN=prior.FORBIDDEN
OLD_FLAGS="set(job) - set(prepared_manifest) == {'dispatch_allowed'} and job['dispatch_admitted'] is False and (job['default_off'] is True) and (prepared_manifest['dispatch_admitted'] is False) and (prepared_manifest['default_off'] is True) and (job['dispatch_allowed'] is True)"
NEW_FLAGS="set(job) - set(prepared_manifest) == {'dispatch_allowed'} and job['dispatch_admitted'] is True and (job['default_off'] is False) and (prepared_manifest['dispatch_admitted'] is False) and (prepared_manifest['default_off'] is True) and (job['dispatch_allowed'] is True)"


def epoch0_archive_tree():
    tree,_=prior.prior.prior.original.prior.prior.archive_tree(5)
    function=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='archive_gate')
    original=copy.deepcopy(function);seams=dict(worker=0,actual_flags=0)
    for node in ast.walk(function):
        if isinstance(node,ast.Constant) and node.value=='grpo31_base_epoch_next_supervisor_v3_resume_20261008.py':
            node.value=Path(supervisor.__file__).name;seams['worker']+=1
        if isinstance(node,ast.BoolOp) and ast.unparse(node)==OLD_FLAGS:
            replacement=ast.parse(NEW_FLAGS,mode='eval').body
            node.values=replacement.values;node.op=replacement.op;seams['actual_flags']+=1
    if seams!=dict(worker=1,actual_flags=1):raise ValueError('Exact actual epoch0 metadata seams required: '+str(seams))
    inverse=copy.deepcopy(function)
    for node in ast.walk(inverse):
        if isinstance(node,ast.Constant) and node.value==Path(supervisor.__file__).name:
            node.value='grpo31_base_epoch_next_supervisor_v3_resume_20261008.py'
        if isinstance(node,ast.BoolOp) and ast.unparse(node)==NEW_FLAGS:
            replacement=ast.parse(OLD_FLAGS,mode='eval').body;node.values=replacement.values;node.op=replacement.op
    if ast.dump(inverse,include_attributes=False)!=ast.dump(original,include_attributes=False):
        raise ValueError('Original archive inverse differs outside identity/actual flags')
    return ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[])),seams


def prepared(epoch):
    namespace=prior.prepared(epoch)
    if epoch==0:
        tree,_=epoch0_archive_tree();exec(compile(tree,__file__+':actual_epoch0_archive','exec'),namespace)
    return namespace


def actual_path(spec,mode,epoch):
    path=prior.actual_path(spec,mode,epoch)
    if not path.name.endswith('-admitted-plan-v4.json'):raise ValueError('Frozen original actual CPU route differs')
    return path.with_name(path.name.replace('-admitted-plan-v4.json','-admitted-plan-v5.json'))


_function=copy.deepcopy(prior._function);_seams=0
for _node in ast.walk(_function):
    if isinstance(_node,ast.Constant) and _node.value=='-preparation-v3.json':
        _node.value='-preparation-v4.json';_seams+=1
if _seams!=1:raise ValueError('Exactly one held CPU route required')
_globals=dict(prior.admission.__globals__,actual_path=actual_path)
exec(compile(ast.fix_missing_locations(ast.Module(body=[_function],type_ignores=[])),__file__, 'exec'),_globals)
admission=_globals['admission']


def main():
    namespace=dict(prior.main.__globals__,prepared=prepared,admission=admission)
    function=FunctionType(prior.main.__code__,namespace,prior.main.__name__,prior.main.__defaults__,prior.main.__closure__)
    function.__kwdefaults__=prior.main.__kwdefaults__
    return function()


if __name__=='__main__':main()
