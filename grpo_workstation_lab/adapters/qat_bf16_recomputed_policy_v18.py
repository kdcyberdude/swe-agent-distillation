"""Factory17 weighted RMS casts plus native actor93 unweighted V rsqrt."""
import qat_bf16_recomputed_policy_v17 as previous
from qat_actor_matched_cast_v_rsqrt_v1 import select_actor_matched_cast_v_rsqrt

bf16_lora_forward=previous.bf16_lora_forward
init_policy=previous.init_policy


def make_policy(base):
    return select_actor_matched_cast_v_rsqrt(previous.make_policy(base))


def select_bf16_adapters(policy):
    return select_actor_matched_cast_v_rsqrt(previous.select_bf16_adapters(policy))
