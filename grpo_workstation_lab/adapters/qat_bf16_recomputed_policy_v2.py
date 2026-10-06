"""Same BF16 factory and loader, with the CUDA-qualified attention v2."""

import gemma_tiled_efficient_training_v2 as attention
import qat_bf16_recomputed_policy_v1 as prior

bf16_lora_forward = prior.bf16_lora_forward
init_policy = prior.init_policy


def select_bf16_adapters(policy):
    policy = prior.select_bf16_adapters(policy)
    policy.config._attn_implementation = attention.register_training_backend()
    return policy


def make_policy(base):
    policy = prior.make_policy(base)
    policy.config._attn_implementation = attention.register_training_backend()
    return policy
