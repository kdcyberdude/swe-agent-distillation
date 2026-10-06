"""ROOT-only fixed grid4 component; default CPU dry, no model or step."""
import argparse
import json
from pathlib import Path
import sys
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import launch_persistent_MLP_input_vjp_component_parent_v1 as previous
import persistent_MLP_input_vjp_grid4_component_v1 as probe

controls, p = previous.controls, previous.p
OUT, CONFIG = probe.OUT, probe.CONFIG
PACKET = LAB / 'reports/persistent_MLP_input_vjp_grid4_component_v1_CPU_candidate.json'
live_preflight = FunctionType(previous.live_preflight.__code__, {**previous.live_preflight.__globals__, 'O': OUT})
for name in ('build', 'review_gate', 'main'):
    old = getattr(previous, name)
    constants = tuple(value.replace('persistent_MLP_input_vjp_component_v1', 'persistent_MLP_input_vjp_grid4_component_v1')
        if isinstance(value, str) else value for value in old.__code__.co_consts)
    globals()[name] = FunctionType(old.__code__.replace(co_consts=constants), globals(), argdefs=old.__defaults__)

if __name__ == '__main__': main()
