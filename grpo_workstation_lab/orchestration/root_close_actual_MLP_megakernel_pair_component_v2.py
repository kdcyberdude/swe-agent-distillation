"""ROOT-only natural retirement of the new owner-binding retry; default dry."""
from types import FunctionType
import root_close_actual_MLP_megakernel_pair_component_v1 as _binding_close_source

PRESETS = {'mlp': ('MLPPAIRMEGAKERNELACTUAL5090V2', 'actual_MLP_megakernel_pair_BCB_v2',
    'b5fa6c69096140c13cf3cc3ed6049bcf3f2764adfafdc8c0e71a26a9698503c6')}
_old = _binding_close_source.immutable_inputs
_code = _old.__code__.replace(co_consts=tuple(value.replace('actual_MLP_megakernel_pair_BCB_component_v1',
    'actual_MLP_megakernel_pair_BCB_component_v2') if isinstance(value, str) else value for value in _old.__code__.co_consts))
immutable_inputs = FunctionType(_code, {**_old.__globals__, **globals()})
classify = _binding_close_source.classify
for _name in ('close', 'main'):
    _old = getattr(_binding_close_source, _name)
    globals()[_name] = FunctionType(_old.__code__, {**_old.__globals__, **globals()}, argdefs=_old.__defaults__)
if __name__ == '__main__': main()
