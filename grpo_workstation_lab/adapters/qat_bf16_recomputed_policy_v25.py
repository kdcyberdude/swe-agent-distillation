"""Factory22 with eager native norms and packed GPU cache lifetime fix."""
import qat_bf16_recomputed_policy_v22 as previous
from qat_actor_eager_native_norm_forward_v2 import select_actor_eager_native_norms

bf16_lora_forward = previous.bf16_lora_forward
init_policy = previous.init_policy


def make_policy(base):
    return select_actor_eager_native_norms(previous.make_policy(base))
