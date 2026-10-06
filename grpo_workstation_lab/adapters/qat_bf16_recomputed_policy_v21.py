"""Factory19 native bases with registered prompt/decode M8 decode row geometry."""
from pathlib import Path
import qat_bf16_recomputed_policy_v19 as previous
from qat_actor_native_marlin_linear_v3 import select_native_marlin_geometry

REGISTRY=Path(__file__).resolve().parents[1]/'reports/k6_native_marlin_actual_segment_registry_v2.json'
bf16_lora_forward=previous.bf16_lora_forward
init_policy=previous.init_policy


def make_policy(base):
    return select_native_marlin_geometry(previous.make_policy(base),base,REGISTRY)
