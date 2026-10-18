"""Operation prototype: BF16/FP32 dX directly from existing Marlin INT4 storage.

Decode the qualified64x32 tiles inside a matrix product, preserving the exact
group32 scale multiplication and BF16 rounding before dot. No full BF16 weight
is allocated. Actual-input FP64/outlier and performance gates on both GPU types
are required before any owner binding or model use.
"""
import triton
import triton.language as tl

TILE_AXES=(0,7,8,10,2,3,4,1,11,5,6,9)


@triton.jit
def _weight_tile(Q,S,SP,NBASE,KBASE,GROUP_N:tl.constexpr):
    groups=KBASE//32+tl.arange(0,4)
    packed_base=groups*2*(GROUP_N*2)+(NBASE//64)*128
    packed=tl.load(Q+packed_base[:,None,None]
        +tl.arange(0,2)[None,:,None]*(GROUP_N*2)+tl.arange(0,128)[None,None,:])
    bits=(packed[:,:,:,None]>>(tl.arange(0,8)[None,None,None,:]*4))&15
    bits=tl.reshape(bits,(4,2,2,2,2,2,2,2,2,2,2,2))
    signed=tl.reshape(tl.permute(bits,(0,7,8,10,2,3,4,1,11,5,6,9)),(4,64,32))-8
    scale_index=groups[:,None]*GROUP_N+NBASE+tl.load(SP+tl.arange(0,64))[None,:]
    scale=tl.load(S+scale_index).to(tl.float32)
    weight=tl.cast(signed.to(tl.float32)*scale[:,:,None],tl.bfloat16,fp_downcast_rounding='rtne')
    return tl.reshape(tl.permute(weight,(1,0,2)),(64,128))


@triton.jit
def _matmul(X,Q,S,SP,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
            GROUP_N:tl.constexpr,OFFSET:tl.constexpr,XM:tl.constexpr,XN:tl.constexpr):
    rows=tl.program_id(0)*64+tl.arange(0,64)
    columns=tl.program_id(1)*128+tl.arange(0,128)
    inner=tl.arange(0,64)
    accumulator=tl.zeros((64,128),tl.float32)
    for tile in range(N//64):
        ns=tile*64+inner
        incoming=tl.load(X+rows[:,None]*XM+ns[None,:]*XN,rows[:,None]<M,other=0)
        weight=_weight_tile(Q,S,SP,OFFSET+tile*64,tl.program_id(1)*128,GROUP_N)
        accumulator=tl.dot(incoming,weight,accumulator,input_precision='ieee',out_dtype=tl.float32)
    value=tl.cast(accumulator,tl.bfloat16,fp_downcast_rounding='rtne')
    tl.store(Y+rows[:,None]*K+columns[None,:],value,rows[:,None]<M)


def matmul(incoming,packed,scales,indices,*,n,k,group_n,offset=0):
    import torch
    assert n>0 and n%64==0 and k>0 and k%128==0 and group_n%64==0
    assert offset>=0 and offset%64==0 and offset+n<=group_n
    assert packed.is_cuda and packed.device.index in range(6)
    assert incoming.is_cuda and scales.is_cuda and incoming.device==packed.device==scales.device
    assert packed.dtype==torch.int32 and incoming.dtype==scales.dtype==torch.bfloat16
    assert incoming.ndim==2 and incoming.shape[1]==n and 0<incoming.shape[0]<=1024
    assert packed.shape==(k//16,group_n*2) and scales.shape==(k//32,group_n)
    assert packed.is_contiguous() and scales.is_contiguous() and all(s>=0 for s in incoming.stride())
    assert len(indices)==2
    for value,count in zip(indices,(1024,64)):
        assert value.device==packed.device and value.dtype==torch.int32 and value.shape==(count,) and value.is_contiguous()
    rows=incoming.shape[0]
    output=torch.empty((rows,k),dtype=torch.bfloat16,device=packed.device)
    _matmul[(triton.cdiv(rows,64),k//128)](incoming,packed,scales,indices[1],output,
        rows,n,k,group_n,offset,*incoming.stride(),num_warps=4,num_stages=2,
        enable_fp_fusion=False,enable_reflect_ftz=False)
    return output
