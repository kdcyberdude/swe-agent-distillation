"""ROOT natural terminal/exact lease and unchanged CURRENT raw/state update gates."""
from types import FunctionType
import root_close_native_CURRENT_eight_async_cycle_v1 as __outer_close_source

globals().update({name:value for name,value in vars(__outer_close_source).items() if not name.startswith('__')})
__close_original=vars(__outer_close_source)['__close_original']
import native_CURRENT_outer_MLP_gate_v1 as eight
for _name,_value in vars(__outer_close_source).items():
    if isinstance(_value,FunctionType) and _value.__globals__ is vars(__outer_close_source):
        _result=FunctionType(_value.__code__,globals(),_value.__name__,_value.__defaults__,_value.__closure__)
        _result.__kwdefaults__=_value.__kwdefaults__;globals()[_name]=_result
IDENTITIES={eight.IDENT:'candidate'}
_outer_identity=validate_identity

def validate_identity(artifact,manifest,owner,admission,release,packet):
    _outer_identity(artifact,manifest,owner,admission,release,packet)
    require(manifest['runtime_contract']['controlled_CURRENT_execution']['outer_MLP_execution']==manifest['outer_MLP_execution'],
        'Actual new MLP checkpoint profile must retain its separate reviewed source descriptor')

if __name__=='__main__':main()
