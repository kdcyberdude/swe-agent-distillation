"""ROOT exact natural closure; unchanged raw/state gates plus admitted selector ledger."""
from types import FunctionType
import root_close_native_CURRENT_outer_MLP_cycle_v1 as __heterogeneous_close_source

globals().update({name:value for name,value in vars(__heterogeneous_close_source).items() if not name.startswith('__')})
__outer_close_source=vars(__heterogeneous_close_source)['__outer_close_source']
__close_original=vars(__heterogeneous_close_source)['__close_original']
import native_CURRENT_heterogeneous_outer_MLP_gate_v1 as eight
for _name,_value in vars(__heterogeneous_close_source).items():
    if isinstance(_value,FunctionType) and _value.__globals__ is vars(__heterogeneous_close_source):
        _result=FunctionType(_value.__code__,globals(),_value.__name__,_value.__defaults__,_value.__closure__)
        _result.__kwdefaults__=_value.__kwdefaults__;globals()[_name]=_result
IDENTITIES={eight.IDENT:'candidate'}
_heterogeneous_identity=validate_identity
def validate_identity(artifact,manifest,owner,admission,release,packet):
    _heterogeneous_identity(artifact,manifest,owner,admission,release,packet)
    require(manifest['runtime_contract']['controlled_CURRENT_execution']['heterogeneous_execution']==manifest['heterogeneous_execution']
        and admission['all_selected_GPUs_released_before_launch'] is True,
        'Actual new selector profile/source and earned prelaunch release witness required')
if __name__=='__main__':main()
