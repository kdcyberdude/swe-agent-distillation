"""ROOT-only namespace retry; unchanged original ownership and resource gates."""
from types import FunctionType
import launch_actual_MLP_paired_FW_BCB_parent_v1 as _binding_parent_source
import actual_MLP_paired_FW_BCB_component_v2 as probe

for _name, _value in vars(_binding_parent_source).items():
    if not _name.startswith('__') and _name != 'probe':
        globals()[_name] = _value
OUT, CONFIG = probe.OUT, probe.CONFIG
PACKET = LAB / 'reports/actual_MLP_paired_FW_BCB_v2_CPU_candidate.json'
live_preflight = FunctionType(_binding_parent_source.live_preflight.__code__,
    {**_binding_parent_source.live_preflight.__globals__, 'O': OUT})
for _name in ('build', 'review_gate', 'main'):
    _old = getattr(_binding_parent_source, _name)
    _code = _old.__code__.replace(co_consts=tuple(value.replace('actual_MLP_paired_FW_BCB_v1',
        'actual_MLP_paired_FW_BCB_v2') if isinstance(value, str) else value for value in _old.__code__.co_consts))
    globals()[_name] = FunctionType(_code, globals(), argdefs=_old.__defaults__)
if __name__ == '__main__': main()
