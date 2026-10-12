"""Root-only fresh original TRAIN49 authority; no paid actor prefix is reused."""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-small-grpo-cycle-'
SOURCE=HERE/(PREFIX+'admit-v8.py')
SOURCE_SHA='22c76a5c9c562ad1e65d1697fe2c1773426b86e3ac0b6bef0c4e77b5c8280999'
PAIRS=[('-v8','-v13'),('-v7.py','-v13.py'),('task43','task49'),('TRAIN43','TRAIN49'),
    ('rich_3675','fastapi_11355'),
    ('7cb07e8147469a56f4233136be8e10df024e102d32e4e351d14882b851b72f70',
     '221c813ac48ec99474ff8c2805e0f4e8f86a978be78760b609f0c15e25c5ec18')]

def write(name,value):
    if name=='runtime-cost':name='runtime-cost-admitted'
    path=HERE/(PREFIX+name+'-v13.json')
    with path.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
    return dict(path=str(path),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def prepared():
    raw=SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SOURCE_SHA:raise ValueError('Original root authority source changed')
    tree=ast.parse(raw.decode());original=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='admit')
    node=copy.deepcopy(original);counts=[0]*len(PAIRS)
    class Routes(ast.NodeTransformer):
        def visit_Constant(self,item):
            if isinstance(item.value,str):
                value=item.value
                for index,(before,after) in enumerate(PAIRS):
                    counts[index]+=value.count(before);value=value.replace(before,after)
                return ast.copy_location(ast.Constant(value),item)
            return item
    node=ast.fix_missing_locations(Routes().visit(node))
    class Inverse(ast.NodeTransformer):
        def visit_Constant(self,item):
            if isinstance(item.value,str):
                value=item.value
                for before,after in reversed(PAIRS):value=value.replace(after,before)
                return ast.copy_location(ast.Constant(value),item)
            return item
    inverse=Inverse().visit(copy.deepcopy(node))
    if not all(counts) or ast.dump(inverse)!=ast.dump(original):raise ValueError('Whole original authority AST inverse failed')
    absence=ast.dump(ast.parse("assert 'resume_epoch' not in prep['baseline_binding']").body[0])
    if sum(ast.dump(statement)==absence for statement in node.body)!=1:raise ValueError('Fresh group resume-epoch absence guard changed')
    spec=importlib.util.spec_from_file_location('_original_root49_authority',SOURCE)
    basis=importlib.util.module_from_spec(spec);spec.loader.exec_module(basis)
    namespace=dict(vars(basis),write=write)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(SOURCE)+':TRAIN49-authority-metadata-only', 'exec'),namespace)
    return namespace['admit']

def admit():return prepared()()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true')
    if not parser.parse_args().admit:print('{"default_off":true,"authority_issued":false,"GPU_calls":0}')
    else:
        assert os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
        resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));signal.alarm(60)
        # Root calls only when immediate all-six exclusive dispatch is ready.
        admit()
