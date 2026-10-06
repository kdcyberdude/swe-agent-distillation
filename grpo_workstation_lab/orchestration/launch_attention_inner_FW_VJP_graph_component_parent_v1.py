"""ROOT-only one-tail graph component; default CPU dry and third priority."""
import argparse
import json
from pathlib import Path
import sys
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import launch_kv_accumulator8767_BCB_parent_v1 as previous
import attention_inner_FW_VJP_graph_component_v1 as probe

controls, p = previous.controls, previous.p
OUT, CONFIG = probe.OUT, probe.CONFIG
PACKET = LAB / 'reports/attention_inner_FW_VJP_graph_component_v1_CPU_candidate.json'
live_preflight = FunctionType(previous.live_preflight.__code__, {**previous.live_preflight.__globals__, 'O': OUT})
for name in ('build', 'review_gate', 'main'):
    old = getattr(previous, name)
    constants = tuple(value.replace('kv_accumulator8767_BCB_v1', 'attention_inner_FW_VJP_graph_component_v1')
        if isinstance(value, str) else 4 if name == 'build' and value == 6 else value for value in old.__code__.co_consts)
    globals()[name] = FunctionType(old.__code__.replace(co_consts=constants), globals(), argdefs=old.__defaults__)

if __name__ == '__main__': main()
