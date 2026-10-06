"""One controlled outer-only MLP candidate; original whole-long dispatch retained."""
from types import FunctionType
import launch_native_CURRENT_eight_async_parent_v1 as __outer_parent_source

globals().update({name:value for name,value in vars(__outer_parent_source).items() if not name.startswith('__')})
__eight_parent_source=vars(__outer_parent_source)['__eight_parent_source']
__parent_source=vars(__outer_parent_source)['__parent_source']
__environment_source_v5=vars(__outer_parent_source)['__environment_source_v5']
import native_CURRENT_outer_MLP_gate_v1 as eight
PARENT_PACKET=eight.PACKET
IDENTITIES={'candidate':(eight.IDENT,29851)}
_changes={'entry':0,'runtime':0}
for _name,_value in vars(__outer_parent_source).items():
    if not isinstance(_value,FunctionType) or _value.__globals__ is not vars(__outer_parent_source):continue
    _constants=[]
    for _constant in _value.__code__.co_consts:
        if _constant=='adapters/native_CURRENT_eight_async_update_v1.py':
            _constant='adapters/native_CURRENT_outer_MLP_update_v1.py';_changes['entry']+=1
        _constants.append(_constant)
    _names=[]
    for _global in _value.__code__.co_names:
        if _global=='native_CURRENT_eight_async_runtime_v1':
            _global='native_CURRENT_outer_MLP_runtime_v1';_changes['runtime']+=1
        _names.append(_global)
    _result=FunctionType(_value.__code__.replace(co_consts=tuple(_constants),co_names=tuple(_names)),
        globals(),_value.__name__,_value.__defaults__,_value.__closure__)
    _result.__kwdefaults__=_value.__kwdefaults__;globals()[_name]=_result
c.require(_changes['entry']>0 and _changes['runtime']>0,'Exact child entry and CPU-runtime import required')

if __name__=='__main__':main()
