"""ROOT-only natural retirement of the new owner-binding retry; default dry."""
from types import FunctionType
import root_close_actual_MLP_paired_FW_component_v1 as _binding_close_source

PRESETS = {'mlp': ('MLPPAIREDFWACTUAL5090V2', 'actual_MLP_paired_FW_BCB_v2',
    'e7b019dca0b9ba8bef005d01a352c19532c281b7fb9117f2b4a413201d1e8b01')}
_old = _binding_close_source.immutable_inputs
_code = _old.__code__.replace(co_consts=tuple(value.replace('actual_MLP_paired_FW_BCB_component_v1',
    'actual_MLP_paired_FW_BCB_component_v2') if isinstance(value, str) else value for value in _old.__code__.co_consts))
immutable_inputs = FunctionType(_code, {**_old.__globals__, **globals()})
classify = _binding_close_source.classify
for _name in ('close', 'main'):
    _old = getattr(_binding_close_source, _name)
    globals()[_name] = FunctionType(_old.__code__, {**_old.__globals__, **globals()}, argdefs=_old.__defaults__)
if __name__ == '__main__': main()
