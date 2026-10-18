"""Decode existing BF16-activation Marlin INT4 storage into native BF16 W.

Inverse packing only; preserve signed nibble minus8, original group32 scale,
FP32 multiplication and BF16 RTNE. No owner/cache replacement or model use.
The native CUDA repack and grouped offsets require an independent GPU canary.
"""
import triton
import triton.language as tl


def permutations():
    forward=[]
    for i in range(32):
        column=i//4;part=[]
        for block in (0,1):
            for row in (2*(i%4),2*(i%4)+1,2*(i%4+4),2*(i%4+4)+1):
                part.append(16*row+column+8*block)
        for tile in range(4):forward.extend(p+256*tile for p in part)
    forward=[forward[start+i] for start in range(0,1024,8) for i in (0,2,4,6,1,3,5,7)]
    assert sorted(forward)==list(range(1024))
    inverse=[0]*1024
    for position,original in enumerate(forward):inverse[original]=position
    scales=[i+8*j for i in range(8) for j in range(8)];inverse_scales=[0]*64
    for position,original in enumerate(scales):inverse_scales[original]=position
    return inverse,inverse_scales


def tables(torch,device):
    assert device.type=='cuda' and device.index in range(6)
    return tuple(torch.tensor(p,dtype=torch.int32,device=device) for p in permutations())


@triton.jit
def _decode(Q,S,P,SP,W,N:tl.constexpr,K:tl.constexpr,GROUP_N:tl.constexpr,OFFSET:tl.constexpr,BLOCK:tl.constexpr):
    index=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    n=index//K+OFFSET;k=index%K;valid=index<N*K
    tiled=((k//16)*(GROUP_N//16)+n//16)*256+(k%16)*16+n%16
    inverse=tl.load(P+tiled%1024)
    shuffled=(tiled//1024)*1024+inverse
    packed=tl.load(Q+shuffled//8,valid,other=0)
    signed=((packed>>((shuffled%8)*4))&15)-8
    scale_index=(k//32)*GROUP_N+n
    scale_index=(scale_index//64)*64+tl.load(SP+scale_index%64)
    scale=tl.load(S+scale_index,valid,other=0).to(tl.float32)
    value=tl.cast(signed.to(tl.float32)*scale,tl.bfloat16,fp_downcast_rounding='rtne')
    tl.store(W+index,value,valid)


def decode(packed,scales,indices,*,n,k,group_n,offset=0):
    import torch
    assert n>0 and k>32 and k%32==0 and group_n%64==0
    assert offset>=0 and offset+n<=group_n
    assert packed.is_cuda and scales.is_cuda and packed.device==scales.device
    assert packed.device.index in range(6)
    assert packed.dtype==torch.int32 and scales.dtype==torch.bfloat16
    assert packed.shape==(k//16,group_n*2) and scales.shape==(k//32,group_n)
    assert packed.is_contiguous() and scales.is_contiguous()
    assert len(indices)==2
    for value,count in zip(indices,(1024,64)):
        assert value.device==packed.device and value.dtype==torch.int32 and value.shape==(count,) and value.is_contiguous()
    weight=torch.empty((n,k),dtype=torch.bfloat16,device=packed.device)
    _decode[(triton.cdiv(n*k,1024),)](packed,scales,*indices,weight,n,k,group_n,offset,1024)
    return weight
