"""Factory9 with actor QK/RoPE and decoder norm/residual pairs; eager GELU."""

import qat_bf16_recomputed_policy_v9 as _frozen9
from qat_actor_aligned_qk_rope_v1 import select_actor_aligned_qk_rope
from qat_actor_fused_norm_residual_v1 import select_actor_fused_norm_residual

bf16_lora_forward, init_policy = _frozen9.bf16_lora_forward, _frozen9.init_policy


def make_policy(base):
    return select_actor_fused_norm_residual(select_actor_aligned_qk_rope(_frozen9.make_policy(base)))
