"""Additive retry: bind the transitive measured callback to this actual owner."""
from types import FunctionType, SimpleNamespace
import actual_MLP_paired_FW_BCB_component_v1 as _paired_binding_source

for _name, _value in vars(_paired_binding_source).items():
    if not _name.startswith('__'):
        globals()[_name] = _value

IDENT = 'MLPPAIREDFWACTUAL5090V2'
UNIT = 'grpo-lab-mlppairedfwactual5090v2.service'
OUT = LAB / 'experiments' / IDENT
CONFIG = LAB / 'configs/actual_MLP_paired_FW_BCB_component_v2.json'
require_memory = _paired_binding_source.memory_snapshot.__globals__['require_memory']
digest, read_json, require = (shared.digest, shared.read_json, shared.require)

# Preserve the original timing/math code and the original mmap lifetime guard.
_mlp_v2_source = SimpleNamespace(**vars(_paired_binding_source._mlp_v2_source))
for _name in ('preflight', 'execution_gate', 'memory_snapshot', 'build_mlp', 'measured', 'measured_phase', 'run_component'):
    _old = getattr(_paired_binding_source, _name)
    _code = _old.__code__.replace(co_consts=tuple(29821 if type(value) is int and value == 29819
        else value.replace('29819', '29821') if isinstance(value, str) else value for value in _old.__code__.co_consts))
    if _code.co_consts == _old.__code__.co_consts: _code = _old.__code__
    globals()[_name] = FunctionType(_code, globals(), argdefs=_old.__defaults__, closure=_old.__closure__)
    globals()[_name].__kwdefaults__ = _old.__kwdefaults__
_old = _paired_binding_source._mlp_v2_source.measured
_mlp_v2_source.measured = FunctionType(_old.__code__, globals(), argdefs=_old.__defaults__, closure=_old.__closure__)
run = FunctionType(_paired_binding_source.run.__code__,
    {**_paired_binding_source.run.__globals__, '_run': run_component})

if __name__ == '__main__':
    parser = ownership.previous.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True); run(parser.parse_args().manifest)
