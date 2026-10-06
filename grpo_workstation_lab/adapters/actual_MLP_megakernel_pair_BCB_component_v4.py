"""Additive retry: all nested measured callbacks use this actual owner."""
from types import FunctionType, SimpleNamespace
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'orchestration'))
import actual_MLP_megakernel_pair_BCB_component_v1 as _mega_binding_source

for _name, _value in vars(_mega_binding_source).items():
    if not _name.startswith('__'):
        globals()[_name] = _value

IDENT = 'MLPPAIRMEGAKERNELACTUAL5090V4'
UNIT = 'grpo-lab-mlppairmegakernelactual5090v4.service'
OUT = LAB / 'experiments' / IDENT
CONFIG = LAB / 'configs/actual_MLP_megakernel_pair_BCB_component_v4.json'
_SHAPE_PROOF_LINKS = None
require_memory = _mega_binding_source.memory_snapshot.__globals__['require_memory']
digest, read_json, require = (shared.digest, shared.read_json, shared.require)

_mlp_v2_source = SimpleNamespace(**vars(_mega_binding_source._mega_previous_source._mlp_v2_source))
_mega_previous_source = SimpleNamespace(**vars(_mega_binding_source._mega_previous_source))
for _name in ('preflight', 'memory_snapshot', 'measured_phase', 'build_mlp', 'measured', 'run_component', '_owned_execution_gate', 'execution_gate'):
    _old = getattr(_mega_binding_source, _name)
    _code = _old.__code__.replace(co_consts=tuple(29835 if type(value) is int and value == 29820
        else value.replace('29820', '29835') if isinstance(value, str) else value for value in _old.__code__.co_consts))
    if _code.co_consts == _old.__code__.co_consts: _code = _old.__code__
    globals()[_name] = FunctionType(_code, globals(), argdefs=_old.__defaults__, closure=_old.__closure__)
    globals()[_name].__kwdefaults__ = _old.__kwdefaults__
_old = _mega_binding_source._mega_previous_source.measured
_mega_previous_source.measured = FunctionType(_old.__code__, globals(), argdefs=_old.__defaults__, closure=_old.__closure__)
_old = _mega_binding_source._mega_previous_source._mlp_v2_source.measured
_mlp_v2_source.measured = FunctionType(_old.__code__, globals(), argdefs=_old.__defaults__, closure=_old.__closure__)
run = FunctionType(_mega_binding_source.run.__code__,
    {**_mega_binding_source.run.__globals__, '_run': run_component})

if __name__ == '__main__':
    parser = ownership.previous.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True); run(parser.parse_args().manifest)
