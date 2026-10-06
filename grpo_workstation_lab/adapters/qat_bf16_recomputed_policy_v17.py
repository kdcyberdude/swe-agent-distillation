"""Factory9 with only actual actor93 weighted RMS preweight BF16 rounding."""
import qat_bf16_recomputed_policy_v9 as previous
from qat_actor_matched_cast_rmsnorm_v1 import select_actor_matched_cast_rmsnorm

bf16_lora_forward=previous.bf16_lora_forward
init_policy=previous.init_policy


def make_policy(base):
    return select_actor_matched_cast_rmsnorm(previous.make_policy(base))


def select_bf16_adapters(policy):
    return select_actor_matched_cast_rmsnorm(previous.select_bf16_adapters(policy))
