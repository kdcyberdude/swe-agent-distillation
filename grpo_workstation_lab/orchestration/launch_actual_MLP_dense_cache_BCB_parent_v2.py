"""V2 CPU-buffer lifetime fix; original ownership/launch code unchanged."""
from pathlib import Path
import sys
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import launch_actual_MLP_dense_cache_BCB_parent_v1 as previous
import actual_MLP_dense_cache_BCB_component_v2 as probe

controls, p = previous.controls, previous.p
OUT, CONFIG = probe.OUT, probe.CONFIG
PACKET = LAB / 'reports/actual_MLP_dense_cache_BCB_v2_CPU_candidate.json'
live_preflight = previous.live_preflight
for name in ('build', 'review_gate', 'main'):
    old = getattr(previous, name)
    constants = tuple(value.replace('actual_MLP_dense_cache_BCB_v1', 'actual_MLP_dense_cache_BCB_v2')
        if isinstance(value, str) else 10 if name == 'build' and value == 6 else value for value in old.__code__.co_consts)
    globals()[name] = FunctionType(old.__code__.replace(co_consts=constants), globals(), argdefs=old.__defaults__)

if __name__ == '__main__': main()
