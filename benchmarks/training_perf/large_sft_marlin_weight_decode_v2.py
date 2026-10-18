"""Read one contiguous Marlin tile and transpose its fixed bit axes.

Every16x64 tile has128 packed words. Unpack once, express the inverse as a
fixed register-layout permutation, load64 scales and write a64x16 BF16 tile.
Keep the original signed nibble/FP32 multiply/BF16 RTNE representation.
"""
import triton
import triton.language as tl

try:
    from . import large_sft_marlin_weight_decode as parent
except ImportError:
    import large_sft_marlin_weight_decode as parent

TILE_AXES=(5,6,8,0,1,2,9,3,4,7)
tables=parent.tables


@triton.jit
def _decode(Q,S,SP,W,K:tl.constexpr,GROUP_N:tl.constexpr,OFFSET:tl.constexpr):
    first_n=tl.program_id(0)*64+OFFSET;first_k=tl.program_id(1)*16
    packed_base=tl.program_id(1)*(GROUP_N*2)+(first_n//64)*128
    packed=tl.load(Q+packed_base+tl.arange(0,128))
    bits=(packed[:,None]>>(tl.arange(0,8)[None,:]*4))&15
    bits=tl.reshape(bits,(2,2,2,2,2,2,2,2,2,2))
    signed=tl.reshape(tl.permute(bits,(5,6,8,0,1,2,9,3,4,7)),(64,16))-8
    n=first_n+tl.arange(0,64);k=first_k+tl.arange(0,16)
    scale_index=(first_k//32)*GROUP_N+first_n+tl.load(SP+tl.arange(0,64))
    scale=tl.load(S+scale_index).to(tl.float32)
    value=tl.cast(signed.to(tl.float32)*scale[:,None],tl.bfloat16,fp_downcast_rounding='rtne')
    tl.store(W+(n-OFFSET)[:,None]*K+k[None,:],value)


def decode(packed,scales,indices,*,n,k,group_n,offset=0):
    import torch
    assert n>0 and n%64==0 and k>32 and k%32==0 and group_n%64==0
    assert offset>=0 and offset%64==0 and offset+n<=group_n
    assert packed.is_cuda and scales.is_cuda and packed.device==scales.device and packed.device.index in range(6)
    assert packed.dtype==torch.int32 and scales.dtype==torch.bfloat16
    assert packed.shape==(k//16,group_n*2) and scales.shape==(k//32,group_n)
    assert packed.is_contiguous() and scales.is_contiguous()
    assert len(indices)==2
    for value,count in zip(indices,(1024,64)):
        assert value.device==packed.device and value.dtype==torch.int32 and value.shape==(count,) and value.is_contiguous()
    weight=torch.empty((n,k),dtype=torch.bfloat16,device=packed.device)
    _decode[(n//64,k//16)](packed,scales,indices[1],weight,k,group_n,offset,num_warps=4)
    return weight
