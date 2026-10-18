"""Two contiguous16x64 Marlin tiles per64x32 BF16 output block.

Reuse one scale vector over its exact original32-column quantization group.
Keep all decoded bits, signed arithmetic and BF16 rounding unchanged.
"""
import triton
import triton.language as tl

try:
    from . import large_sft_marlin_weight_decode_v2 as parent
except ImportError:
    import large_sft_marlin_weight_decode_v2 as parent

TILE_AXES=(6,7,9,1,2,3,0,10,4,5,8)
tables=parent.tables


@triton.jit
def _decode(Q,S,SP,W,K:tl.constexpr,GROUP_N:tl.constexpr,OFFSET:tl.constexpr):
    first_n=tl.program_id(0)*64+OFFSET;first_k=tl.program_id(1)*32
    packed_base=tl.program_id(1)*2*(GROUP_N*2)+(first_n//64)*128
    packed=tl.load(Q+packed_base+tl.arange(0,2)[:,None]*(GROUP_N*2)+tl.arange(0,128)[None,:])
    bits=(packed[:,:,None]>>(tl.arange(0,8)[None,None,:]*4))&15
    bits=tl.reshape(bits,(2,2,2,2,2,2,2,2,2,2,2))
    signed=tl.reshape(tl.permute(bits,(6,7,9,1,2,3,0,10,4,5,8)),(64,32))-8
    n=first_n+tl.arange(0,64);k=first_k+tl.arange(0,32)
    scale_index=tl.program_id(1)*GROUP_N+first_n+tl.load(SP+tl.arange(0,64))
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
    _decode[(n//64,k//32)](packed,scales,indices[1],weight,k,group_n,offset,num_warps=4)
    return weight
