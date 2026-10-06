"""ROOT-only FW reuse discriminator; original actual MLP resources, default dry."""
import argparse
import json
from pathlib import Path
import sys
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import launch_actual_MLP_dense_cache_BCB_parent_v3 as previous
import actual_MLP_paired_FW_BCB_component_v1 as probe

controls, p = previous.controls, previous.p
OUT, CONFIG = probe.OUT, probe.CONFIG
PACKET = LAB / 'reports/actual_MLP_paired_FW_BCB_v1_CPU_candidate.json'
live_preflight = FunctionType(previous.live_preflight.__code__, {**previous.live_preflight.__globals__, 'O': OUT})
for name in ('build', 'review_gate', 'main'):
    old = getattr(previous, name)
    constants = tuple(value.replace('actual_MLP_dense_cache_BCB_v3', 'actual_MLP_paired_FW_BCB_v1')
        if isinstance(value, str) else 4 if name == 'build' and type(value) is int and value == 12
        else value for value in old.__code__.co_consts)
    globals()[name] = FunctionType(old.__code__.replace(co_consts=constants), {**old.__globals__, **globals()}, argdefs=old.__defaults__)

if __name__ == '__main__': main()
