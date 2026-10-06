"""Bind unchanged natural-terminal/exact-lease closure to the fixed same-CTA job."""
from types import FunctionType
import root_close_actual_MLP_components_v1 as previous

PRESETS = {'persistent': ('PERSISTENTMLPVJPSAMECTACOMPONENT5090V1',
    'persistent_MLP_input_vjp_same_CTA_component_v1',
    '1acec143373c8160fc3957cf32a4896f2c1e832896fb87e02fbd9979533cbd3e')}
_old = previous.immutable_inputs
_code = _old.__code__.replace(co_consts=tuple(value.replace('persistent_MLP_input_vjp_component_v1',
    'persistent_MLP_input_vjp_same_CTA_component_v1') if isinstance(value, str) else value for value in _old.__code__.co_consts))
immutable_inputs = FunctionType(_code, {**_old.__globals__, **globals()})
for _name in ('close', 'main'):
    _old = getattr(previous, _name)
    globals()[_name] = FunctionType(_old.__code__, {**_old.__globals__, **globals()}, argdefs=_old.__defaults__)

if __name__ == '__main__': main()
