"""Preserve original natural fresh closure and all epoch gates for FAST2."""
from types import FunctionType
import root_close_native_CURRENT_original_factory_fresh_v2 as __namespace_source_v3

globals().update({name:value for name,value in vars(__namespace_source_v3).items() if not name.startswith('__')})
for _name,_value in vars(__namespace_source_v3).items():
    if isinstance(_value,FunctionType) and _value.__globals__ is vars(__namespace_source_v3):
        _bound=FunctionType(_value.__code__,globals(),_value.__name__,_value.__defaults__,_value.__closure__)
        _bound.__kwdefaults__=_value.__kwdefaults__;globals()[_name]=_bound
IDS={'RESUMNATIVEK6RESTOREV6CURRENTBASE1':'baseline','RESUMNATIVEK6RESTOREV6CURRENTFAST2':'candidate'}
_epochs=set()

if __name__=='__main__':main()
