"""Held candidate namespace plus truthful existing-preflight release attestation."""
import ast
import copy
from types import FunctionType
import launch_native_CURRENT_outer_MLP_parent_v1 as __heterogeneous_parent_source

globals().update({name:value for name,value in vars(__heterogeneous_parent_source).items() if not name.startswith('__')})
for _private in ('__outer_parent_source','__eight_parent_source','__parent_source','__environment_source_v5'):
    globals()[_private]=vars(__heterogeneous_parent_source)[_private]
import native_CURRENT_connections_outer_MLP_gate_v1 as eight
PARENT_PACKET=eight.PACKET
IDENTITIES={'candidate':(eight.IDENT,29853)}
_changes={'entry':0,'runtime':0}
for _name,_value in vars(__heterogeneous_parent_source).items():
    if not isinstance(_value,FunctionType) or _value.__globals__ is not vars(__heterogeneous_parent_source):continue
    _constants=[]
    for _constant in _value.__code__.co_consts:
        if _constant=='adapters/native_CURRENT_outer_MLP_update_v1.py':
            _constant='adapters/native_CURRENT_connections_outer_MLP_update_v1.py';_changes['entry']+=1
        _constants.append(_constant)
    _names=[]
    for _global in _value.__code__.co_names:
        if _global=='native_CURRENT_outer_MLP_runtime_v1':
            _global='native_CURRENT_connections_outer_MLP_runtime_v1';_changes['runtime']+=1
        _names.append(_global)
    _result=FunctionType(_value.__code__.replace(co_consts=tuple(_constants),co_names=tuple(_names)),
        globals(),_value.__name__,_value.__defaults__,_value.__closure__)
    _result.__kwdefaults__=_value.__kwdefaults__;globals()[_name]=_result
c.require(_changes['entry']>0 and _changes['runtime']>0,'Only new entry and CPU-runtime imports required')
# The unchanged live_preflight rejects every selected GPU compute application
# before this original admission dictionary is published or any job launches.
_connections_execution=copy.deepcopy(__heterogeneous_parent_source._execution);_changes=0
for _node in ast.walk(_connections_execution):
    if isinstance(_node,ast.Call) and ast.unparse(_node.func)=='p.create' and len(_node.args)==2 \
            and ast.unparse(_node.args[0])=="artifact / 'parent_admission_v1.json'":
        c.require(isinstance(_node.args[1],ast.Dict),'Exact original admission dictionary required')
        _node.args[1].keys.append(ast.Constant('all_selected_GPUs_released_before_launch'))
        _node.args[1].values.append(ast.Constant(True));_changes+=1
c.require(_changes==1,'Exactly one earned-preflight selector release attestation required')
exec(compile(ast.fix_missing_locations(_connections_execution),__file__,'exec'),globals())
_execute_v4=_current_execute
_connections_build=build
def build(args):
    manifest,ready=_connections_build(args)
    if manifest is None:return manifest,ready # Entire original long fallback already selected.
    command=manifest['command'];boundary=command.index('/usr/bin/python3')
    c.require(not any(value.startswith(('CUDA_DEVICE_MAX_CONNECTIONS=','CUDA_DEVICE_MAX_COPY_CONNECTIONS='))
        for value in command[:boundary]),'No inherited implicit connection settings admitted')
    command[boundary:boundary]=['CUDA_DEVICE_MAX_CONNECTIONS=8','CUDA_DEVICE_MAX_COPY_CONNECTIONS=8']
    c.require(command[command.index('/usr/bin/python3'):]==manifest['coordinator_command'],
        'Original coordinator and child protocol unchanged; every fresh worker configures its rank before Torch')
    return manifest,ready

if __name__=='__main__':main()
