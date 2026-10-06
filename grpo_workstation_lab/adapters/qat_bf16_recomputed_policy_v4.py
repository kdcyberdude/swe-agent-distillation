"""Existing BF16 rank32 loader with the actual global-head attention grouping."""

import gemma_tiled_efficient_training_v4 as attention
import qat_bf16_recomputed_policy_v2 as prior

bf16_lora_forward, init_policy = prior.bf16_lora_forward, prior.init_policy


def make_policy(base):
    policy = prior.make_policy(base)
    policy.config._attn_implementation = attention.register_training_backend()
    return policy
