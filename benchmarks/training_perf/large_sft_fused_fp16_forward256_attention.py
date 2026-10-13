"""Frozen FP16 fused-forward body with joined-pack query256 backward.

BF16 represented QKV and outputs/model remain; FP16 only in forward. Native
query256 partition returns, but joined-head reductions still require fresh
operation/training qualification. No framework or CUDA access on import.
"""
import hashlib
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_fused_fp16_forward_attention as forward
    from . import large_sft_joined_pack256_attention as backward
except ImportError:
    import large_sft_fused_fp16_forward_attention as forward
    import large_sft_joined_pack256_attention as backward

LENGTHS = backward.LENGTHS
FORWARD_SHA = '0eeb1e41b673132237efcb10f3d361274a1a6dd72a0fa9a1fe5724fee54a88cd'


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit FP16-forward/query256 admission required')
    if hashlib.sha256(Path(forward.__file__).read_bytes()).hexdigest() != FORWARD_SHA:
        raise ValueError('Frozen FP16-forward provider changed')
    factory = FunctionType(forward.create.__code__,
        dict(forward.create.__globals__, backward=backward), 'fp16_forward256_create',
        forward.create.__defaults__, forward.create.__closure__)
    core = factory(torch, enabled=True)
    core.candidate_arithmetic = core.candidate_arithmetic.replace(
        'unchanged joined_pack dual-BF16/FP32 VJP',
        'joined_pack256 dual-BF16/FP32 VJP; global query256/KVbatch1, local query1024/KVbatch4')
    return core
