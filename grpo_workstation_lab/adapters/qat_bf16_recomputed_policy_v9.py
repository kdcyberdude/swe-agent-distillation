"""Same factory8 weights/norms with attention8 input-release and return-transfer fix."""
import gemma_tiled_efficient_training_v8 as attention
import qat_bf16_recomputed_policy_v8 as previous

bf16_lora_forward = previous.bf16_lora_forward
init_policy = previous.init_policy


def select_bf16_adapters(policy):
    policy = previous.select_bf16_adapters(policy)
    policy.config._attn_implementation = attention.register_training_backend()
    return policy


def make_policy(base):
    policy = previous.make_policy(base)
    policy.config._attn_implementation = attention.register_training_backend()
    return policy
