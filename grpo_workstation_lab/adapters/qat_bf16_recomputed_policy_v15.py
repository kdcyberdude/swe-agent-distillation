"""Factory10 with actor QK/RoPE and explicit row-stat carry and terminal norm; actor GELU."""

import qat_bf16_recomputed_policy_v10 as _frozen10
from qat_actor_aligned_qk_rope_v1 import select_actor_aligned_qk_rope
from qat_actor_fused_norm_carry_v1 import select_actor_fused_norm_carry

bf16_lora_forward, init_policy = _frozen10.bf16_lora_forward, _frozen10.init_policy


def make_policy(base):
    return select_actor_fused_norm_carry(select_actor_aligned_qk_rope(_frozen10.make_policy(base)))
