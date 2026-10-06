"""ROOT-only actual MLP component; default dry, original ownership parent reused."""
from pathlib import Path
import sys
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import launch_kv_accumulator8767_BCB_parent_v1 as previous
import actual_MLP_dense_cache_BCB_component_v1 as probe

controls, p = previous.controls, previous.p
OUT, CONFIG = probe.OUT, probe.CONFIG
PACKET = LAB / 'reports/actual_MLP_dense_cache_BCB_v1_CPU_candidate.json'
live_preflight = FunctionType(previous.live_preflight.__code__, {**previous.live_preflight.__globals__, 'O': OUT})

for name in ('build', 'review_gate', 'main'):
    old = getattr(previous, name)
    code = old.__code__.replace(co_consts=tuple(value.replace('kv_accumulator8767_BCB', 'actual_MLP_dense_cache_BCB')
        if isinstance(value, str) else value for value in old.__code__.co_consts))
    bound = FunctionType(code, {**previous.__dict__, **globals()}, argdefs=old.__defaults__)
    globals()[name] = bound

# Main must use this module's actual source-bound build/review/live callbacks.
main = FunctionType(main.__code__, {**main.__globals__, **globals()})

if __name__ == '__main__': main()
