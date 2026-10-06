"""Factory10 plus bounded actor-aligned Q/K norm and RoPE rounding."""

import qat_bf16_recomputed_policy_v10 as previous
from qat_actor_aligned_qk_rope_v1 import select_actor_aligned_qk_rope

bf16_lora_forward, init_policy = previous.bf16_lora_forward, previous.init_policy


def make_policy(base):
    return select_actor_aligned_qk_rope(previous.make_policy(base))
