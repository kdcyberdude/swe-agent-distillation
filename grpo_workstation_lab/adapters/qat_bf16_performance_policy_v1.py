"""Factory25 with the bounded KV-accumulator attention candidate."""
import qat_bf16_recomputed_policy_v25 as previous
import gemma_kv_accumulator_attention_v1 as attention

bf16_lora_forward = previous.bf16_lora_forward
init_policy = previous.init_policy


def make_policy(base):
    policy = previous.make_policy(base)
    policy.config._attn_implementation = attention.register_training_backend()
    return policy
