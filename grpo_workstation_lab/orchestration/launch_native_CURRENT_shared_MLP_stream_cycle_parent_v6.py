"""Retain V5 environment/FAST2 behavior with the inherited main packet protocol."""
from types import FunctionType
import launch_native_CURRENT_shared_MLP_stream_cycle_parent_v5 as __packet_source_v6

globals().update({name:value for name,value in vars(__packet_source_v6).items() if not name.startswith('__')})
__parent_source=vars(__packet_source_v6)['__parent_source']
__environment_source_v5=vars(__packet_source_v6)['__environment_source_v5']
for _name,_value in vars(__packet_source_v6).items():
    if isinstance(_value,FunctionType) and _value.__globals__ is vars(__packet_source_v6):
        _bound=FunctionType(_value.__code__,globals(),_value.__name__,_value.__defaults__,_value.__closure__)
        _bound.__kwdefaults__=_value.__kwdefaults__;globals()[_name]=_bound
PARENT_PACKET=G/'reports/native_CURRENT_shared_MLP_stream_parent_v6_CPU_readiness.json'

if __name__=='__main__':main()
