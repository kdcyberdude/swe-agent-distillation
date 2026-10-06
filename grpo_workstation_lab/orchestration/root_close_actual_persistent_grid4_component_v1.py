"""Only bind the unchanged dynamic component closure to the fixed grid4 job."""
from types import FunctionType
import root_close_actual_MLP_components_v1 as previous

PRESETS = {'persistent': ('PERSISTENTMLPVJPGRID4COMPONENT5090V1',
    'persistent_MLP_input_vjp_grid4_component_v1',
    'be300a7fec37e27fa936f995ce5841554e39cfe1e15ba4a4574b057ddcd98571')}
_old = previous.immutable_inputs
_code = _old.__code__.replace(co_consts=tuple(value.replace('persistent_MLP_input_vjp_component_v1',
    'persistent_MLP_input_vjp_grid4_component_v1') if isinstance(value, str) else value for value in _old.__code__.co_consts))
immutable_inputs = FunctionType(_code, {**_old.__globals__, **globals()})
for _name in ('close', 'main'):
    _old = getattr(previous, _name)
    globals()[_name] = FunctionType(_old.__code__, {**_old.__globals__, **globals()}, argdefs=_old.__defaults__)

if __name__ == '__main__': main()
