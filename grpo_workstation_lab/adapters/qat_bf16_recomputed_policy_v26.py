"""Factory25 with only the BF16 efficient attention9 backend selected."""
import qat_bf16_recomputed_policy_v25 as previous
import gemma_tiled_efficient_training_v9 as attention

bf16_lora_forward = previous.bf16_lora_forward
init_policy = previous.init_policy


def make_policy(base):
    policy = previous.make_policy(base)
    policy.config._attn_implementation = attention.register_training_backend()
    return policy
