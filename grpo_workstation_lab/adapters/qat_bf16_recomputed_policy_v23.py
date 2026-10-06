"""Factory22 bounded native base with literal actor93 norm forward values."""
import qat_bf16_recomputed_policy_v22 as previous
from qat_actor_literal_norm_forward_v1 import select_actor_literal_norms

bf16_lora_forward = previous.bf16_lora_forward
init_policy = previous.init_policy


def make_policy(base):
    return select_actor_literal_norms(previous.make_policy(base))
