"""Factory18 norms with frozen native Marlin base linear forwards."""
import qat_bf16_recomputed_policy_v18 as previous
from qat_actor_native_marlin_linear_v4 import select_native_marlin_base

bf16_lora_forward=previous.bf16_lora_forward
init_policy=previous.init_policy


def make_policy(base):
    return select_native_marlin_base(previous.make_policy(base),base)
