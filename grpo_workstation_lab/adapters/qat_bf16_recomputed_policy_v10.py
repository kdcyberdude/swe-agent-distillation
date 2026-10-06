"""Factory9 with only the compiled actor's FP32 single-round GELU/up arithmetic."""

import qat_bf16_recomputed_policy_v9 as previous
from qat_actor_aligned_gelu_mlp_v1 import select_actor_aligned_gelu

bf16_lora_forward, init_policy = previous.bf16_lora_forward, previous.init_policy


def make_policy(base):
    return select_actor_aligned_gelu(previous.make_policy(base))
