"""Bounded BF16/FP32 GEMM launch choices for current frozen-input gradients.

Only tile dimensions and software-pipeline depth vary. Reuse the identical
grouped IEEE BF16 dot/FP32 accumulator and BF16 output implementation.
"""
from functools import lru_cache
from types import FunctionType

try:
    from . import large_sft_bf16_linear as parent
except ImportError:
    import large_sft_bf16_linear as parent

CONFIGS=((64,128,32,4,3),(64,128,32,4,2),(64,128,64,4,2),
    (64,128,128,4,1),(128,64,32,4,3),(128,64,64,4,2),(64,64,64,4,3))


@lru_cache(maxsize=7)
def operation(config):
    assert type(config) is tuple and all(type(v) is int for v in config) and config in CONFIGS
    bm,bn,bk,warps,stages=config
    return FunctionType(parent.matmul.__code__,{**parent.matmul.__globals__,
        'CONFIGS':{(bm,bn,bk):(warps,stages)}},'matmul')
