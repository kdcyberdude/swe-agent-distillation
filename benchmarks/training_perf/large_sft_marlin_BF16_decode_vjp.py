"""Operation prototype: BF16 tile permutation and packed Marlin decoding.

Preserve the original BF16 represented weights and FP32 dot/reduction order.
Use packed BF16 arithmetic instead of permuting INT32 values then multiplying
in FP32. Actual checkpoint word, FP64 and cost gates precede any model use.
"""
from types import FunctionType
import triton
import triton.language as tl

try:
    from . import large_sft_marlin_fused_vjp as parent
except ImportError:
    import large_sft_marlin_fused_vjp as parent


@triton.jit
def _signed(bits):
    magic=(bits|0x4300).to(tl.uint16).to(tl.bfloat16,bitcast=True)
    return tl.inline_asm_elementwise(
        "{ .reg .b32 one, bias; mov.b32 one, 0x3f803f80; mov.b32 bias, 0xc308c308; fma.rn.bf16x2 $0, $1, one, bias; }",
        constraints='=r,r',args=[magic],dtype=tl.bfloat16,is_pure=True,pack=2)


@triton.jit
def _product(signed,scale):
    # A negative-zero addend preserves the sign of a zero product. BF16 input
    # products are exact in FP32; this rounds directly to the same BF16 word
    # for normal represented checkpoint scales (including signed zero).
    return tl.inline_asm_elementwise(
        "{ .reg .b32 zero; mov.b32 zero, 0x80008000; fma.rn.bf16x2 $0, $1, $2, zero; }",
        constraints='=r,r,r',args=[signed,scale],dtype=tl.bfloat16,is_pure=True,pack=2)


@triton.jit
def _weight_tile(Q,S,SP,NBASE,KBASE,GROUP_N:tl.constexpr):
    groups=KBASE//32+tl.arange(0,4)
    packed_base=groups*2*(GROUP_N*2)+(NBASE//64)*128
    packed=tl.load(Q+packed_base[:,None,None]
        +tl.arange(0,2)[None,:,None]*(GROUP_N*2)+tl.arange(0,128)[None,None,:])
    bits=(packed[:,:,:,None]>>(tl.arange(0,8)[None,None,None,:]*4))&15
    signed=_signed(bits)
    signed=tl.reshape(signed,(4,2,2,2,2,2,2,2,2,2,2,2))
    signed=tl.reshape(tl.permute(signed,(0,7,8,10,2,3,4,1,11,5,6,9)),(4,64,32))
    scale_index=groups[:,None]*GROUP_N+NBASE+tl.load(SP+tl.arange(0,64))[None,:]
    scale=tl.load(S+scale_index)
    weight=_product(signed,scale[:,:,None])
    return tl.reshape(tl.permute(weight,(1,0,2)),(64,128))


# Keep the original launch guards, natural-tail masks and every dot iteration.
_matmul=triton.jit(FunctionType(parent._matmul.fn.__code__,
    {**parent._matmul.fn.__globals__,'_weight_tile':_weight_tile},'_matmul'))
matmul=FunctionType(parent.matmul.__code__,{**parent.matmul.__globals__,'_matmul':_matmul},'matmul')
