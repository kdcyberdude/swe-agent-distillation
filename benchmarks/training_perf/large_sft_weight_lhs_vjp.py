"""Operation prototype: put quantized weights on the left of the BF16 dot.

Compute Y.T = W.T @ incoming.T and transpose only the final output store.
This tests the MMA operand layout without changing represented weights or
allocating another weight format. FP64 and cost qualification remain required.
"""
from types import FunctionType

try:
    from . import large_sft_marlin_BF16_decode_vjp as packed
except ImportError:
    import large_sft_marlin_BF16_decode_vjp as packed

triton=packed.triton;tl=packed.tl
_weight_tile=packed._weight_tile


@triton.jit
def _matmul(X,Q,S,SP,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
            GROUP_N:tl.constexpr,OFFSET:tl.constexpr,XM:tl.constexpr,XN:tl.constexpr):
    rows=tl.program_id(0)*64+tl.arange(0,64)
    columns=tl.program_id(1)*128+tl.arange(0,128)
    inner=tl.arange(0,64)
    accumulator=tl.zeros((128,64),tl.float32)
    for tile in range(N//64):
        ns=tile*64+inner
        incoming=tl.load(X+rows[None,:]*XM+ns[:,None]*XN,rows[None,:]<M,other=0)
        weight=tl.trans(_weight_tile(Q,S,SP,OFFSET+tile*64,tl.program_id(1)*128,GROUP_N))
        accumulator=tl.dot(weight,incoming,accumulator,input_precision='ieee',out_dtype=tl.float32)
    value=tl.cast(accumulator,tl.bfloat16,fp_downcast_rounding='rtne')
    tl.store(Y+rows[None,:]*K+columns[:,None],value,rows[None,:]<M)


matmul=FunctionType(packed.parent.matmul.__code__,{**packed.parent.matmul.__globals__,'_matmul':_matmul},'matmul')
