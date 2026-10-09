"""Original ACTING reader; original native-stop to parsed-tool HTTP mapping."""
import ast
import copy
import hashlib
from pathlib import Path
from types import FunctionType

import grpo31_ACTING_observer_profile_CPU_readout_resume_20261009 as prior

if hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest()!='734d4c0b6d7e61f0d2f8ab02967b6df7f6a021d3c08c1c9c0a7c44d3afffa47c':
    raise ValueError('Frozen failed ACTING v1 reader changed')


def route(mode):
    prior.require(mode in prior.MODES,'One frozen ACTING diagnostic mode')
    return (prior.HERE/(prior.PREFIX+'CPU-'+mode+'-ready-preparation-v2.json'),
        prior.HERE/(prior.PREFIX+'CPU-'+mode+'-admitted-plan-v2.json'),
        prior.HERE/(prior.PREFIX+'CPU-'+mode+'-result-v2.json'))


def original_finish_mapping(terminal,choice):
    # Compile the exact installed original chat binding predicate, whose full
    # token/position/score/neutral/terminal checks still run in receipt_case.
    source=prior.ADAPTERS/'live_sampler_binding_v1.py'
    tree=ast.parse(source.read_text())
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='bind_http_completion')
    calls=[n for n in ast.walk(function) if isinstance(n,ast.Call)
        and isinstance(n.func,ast.Name) and n.func.id=='require'
        and len(n.args)==2 and isinstance(n.args[1],ast.Constant)
        and n.args[1].value=='HTTP/native terminal reason mismatch']
    prior.require(len(calls)==1,'One original terminal mapping predicate')
    return bool(eval(compile(ast.Expression(calls[0].args[0]),str(source),'eval'),
        {'choice':choice,'native_finish_reason':terminal['finish_reason']}))


def receipt_reader():
    source=Path(prior.original.__file__).read_text()
    node=copy.deepcopy(next(n for n in ast.parse(source).body
        if isinstance(n,ast.FunctionDef) and n.name=='receipt_case'))
    before=copy.deepcopy(node);changes=[];counts={'chat_format':0,'original_finish_mapping':0}
    for child in ast.walk(node):
        if isinstance(child,ast.Constant) and child.value=='summary':
            changes.append((child,'value',child.value));child.value='request';counts['chat_format']+=1
        if isinstance(child,ast.Compare) and ast.unparse(child)=="terminal['finish_reason'] == choice['finish_reason']":
            # Parent BoolOp values carries this comparator; replace only that
            # child through the complete original boolean expression below.
            pass
    for parent in ast.walk(node):
        for field,value in ast.iter_fields(parent):
            if not isinstance(value,list):continue
            for index,child in enumerate(value):
                if isinstance(child,ast.Compare) and ast.unparse(child)=="terminal['finish_reason'] == choice['finish_reason']":
                    changes.append((value,index,child));value[index]=ast.parse('original_finish_mapping(terminal,choice)',mode='eval').body
                    counts['original_finish_mapping']+=1
    routed=copy.deepcopy(node)
    for obj,key,value in reversed(changes):
        if isinstance(obj,list):obj[key]=value
        else:setattr(obj,key,value)
    prior.require(counts=={'chat_format':3,'original_finish_mapping':1}
        and ast.dump(node,include_attributes=False)==ast.dump(before,include_attributes=False),
        'Exact original receipt inverse outside declared format/mapping routes')
    namespace=dict(prior.original.__dict__,original_finish_mapping=original_finish_mapping)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[routed],type_ignores=[])),__file__,'exec'),namespace)
    return namespace['receipt_case']


def prepared():
    namespace=dict(prior.__dict__,__file__=str(Path(__file__).resolve()),route=route,receipt_reader=receipt_reader)
    for name,value in prior.__dict__.items():
        if isinstance(value,FunctionType) and value.__globals__ is prior.__dict__:
            result=FunctionType(value.__code__,namespace,value.__name__,value.__defaults__,value.__closure__)
            result.__kwdefaults__=value.__kwdefaults__;namespace[name]=result
    namespace.update(route=route,receipt_reader=receipt_reader)
    return namespace


if __name__=='__main__':prepared()['main']()
