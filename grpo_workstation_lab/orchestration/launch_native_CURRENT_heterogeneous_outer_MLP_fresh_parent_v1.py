"""Original six-rank factory fresh mechanics in a new held candidate namespace."""
from types import FunctionType
import launch_native_CURRENT_outer_MLP_fresh_parent_v1 as __heterogeneous_fresh_source

globals().update({name:value for name,value in vars(__heterogeneous_fresh_source).items() if not name.startswith('__')})
__outer_fresh_source=vars(__heterogeneous_fresh_source)['__outer_fresh_source']
__fresh_parent_original=vars(__heterogeneous_fresh_source)['__fresh_parent_original']
import native_CURRENT_heterogeneous_outer_MLP_fresh_restore_worker_v1 as worker
import native_CURRENT_heterogeneous_outer_MLP_runtime_v1 as current
import native_CURRENT_heterogeneous_outer_MLP_gate_v1 as eight
WORKER=Path(worker.__file__);PARENT_PACKET=eight.PACKET;PORT=29854;update_manifest_link=None
_replacements={'RESUMNATIVEK6RESTOREV6CURRENTOUTERMLP1':eight.RESTORE_IDENT,
    'native_CURRENT_outer_MLP_v1_CPU_candidate':'native_CURRENT_heterogeneous_outer_MLP_v1_CPU_candidate',
    'native_CURRENT_outer_MLP_v1_independent_source_review':'native_CURRENT_heterogeneous_outer_MLP_v1_independent_source_review',
    'outer_MLP_execution':'heterogeneous_execution'}
_changes={'descriptor':0,'entry':0,'port':0}
for _name,_value in vars(__heterogeneous_fresh_source).items():
    if not isinstance(_value,FunctionType) or _value.__globals__ is not vars(__heterogeneous_fresh_source):continue
    _constants=[]
    for _constant in _value.__code__.co_consts:
        if type(_constant) is int and _constant==29852:_constant=29854;_changes['port']+=1
        if isinstance(_constant,str):
            if _constant=='outer_MLP_execution':_changes['descriptor']+=1
            _constant=_replacements.get(_constant,_constant)
            if 'import native_CURRENT_outer_MLP_fresh_restore_worker_v1 as restore' in _constant:
                _constant=_constant.replace('import native_CURRENT_outer_MLP_fresh_restore_worker_v1 as restore',
                    'import native_CURRENT_heterogeneous_outer_MLP_fresh_restore_worker_v1 as restore');_changes['entry']+=1
        _constants.append(_constant)
    _result=FunctionType(_value.__code__.replace(co_consts=tuple(_constants)),globals(),
        _value.__name__,_value.__defaults__,_value.__closure__)
    _result.__kwdefaults__=_value.__kwdefaults__;globals()[_name]=_result
# The inherited constructor retains _result as a second alias of the same
# rebuilt _eight_fresh_build function; both aliases carry the identical port.
c.require(_changes['descriptor']==1 and _changes['entry']>0 and _changes['port']==2,'Exact fresh descriptor/entry/port deltas required')
if __name__=='__main__':main()
