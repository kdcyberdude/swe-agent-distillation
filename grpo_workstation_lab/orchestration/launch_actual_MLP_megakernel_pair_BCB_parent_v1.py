"""ROOT-only optional mega pair discriminator; default dry and actual shape gate."""
import argparse
import json
from pathlib import Path
import sys
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import launch_actual_MLP_paired_FW_BCB_parent_v1 as previous
import actual_MLP_megakernel_pair_BCB_component_v1 as probe

controls, p = previous.controls, previous.p
OUT, CONFIG = probe.OUT, probe.CONFIG
PACKET = LAB / 'reports/actual_MLP_megakernel_pair_BCB_v1_CPU_candidate.json'
_resource_preflight = FunctionType(previous.live_preflight.__code__, {**previous.live_preflight.__globals__, 'O': OUT})


def live_preflight(manifest):
    probe.qualified_same_CTA_component()  # Refuse before any live resource query/lease when proof is absent.
    return _resource_preflight(manifest)


for name in ('build', 'review_gate', 'main'):
    old = getattr(previous, name)
    constants = tuple(value.replace('actual_MLP_paired_FW_BCB_v1', 'actual_MLP_megakernel_pair_BCB_v1')
        if isinstance(value, str) else value for value in old.__code__.co_consts)
    globals()[name] = FunctionType(old.__code__.replace(co_consts=constants), {**old.__globals__, **globals()}, argdefs=old.__defaults__)

if __name__ == '__main__': main()
