"""Operation-only group32 W4/BF16 projections with FP32 accumulation.

Repack the original unsigned nibbles along output columns, without quantizing
weights or activations. The represented weight remains BF16((q-8)*scale).
Column packing and grouped GEMM ordering follow the mechanisms reviewed in
GemLite f649e80e3014; this is a separate fixed-geometry prototype. No model
binding, numerical qualification or performance claim is made here.
"""
import triton
import triton.language as tl

CONFIGS={(64,128,32):(4,3),(128,128,64):(8,2)}


@triton.jit
def _pack(Q,P,N:tl.constexpr,K:tl.constexpr):
    ns=tl.program_id(1)*64+tl.arange(0,64)
    ks=tl.program_id(0)*32+tl.arange(0,32)
    raw=tl.load(Q+ns[:,None]*(K//8)+ks[None,:]//8)
    unsigned=(raw>>((ks[None,:]%8)*4))&15
    columns=tl.reshape(tl.trans(unsigned),(32,8,8))
    words=tl.sum(columns<<(tl.arange(0,8)[None,None,:]*4),axis=2)
    tl.store(P+ks[:,None]*(N//8)+tl.program_id(1)*8+tl.arange(0,8)[None,:],words)


@triton.jit
def _weights(P,S,N:tl.constexpr,ns,ks):
    packed=tl.load(P+ks[:,None]*(N//8)+ns[None,:]//8)
    unsigned=(packed>>((ns[None,:]%8)*4))&15
    scale=tl.load(S+(ks[:,None]//32)*N+ns[None,:]).to(tl.float32)
    value=(unsigned.to(tl.float32)-8)*scale
    return tl.cast(value,tl.bfloat16,fp_downcast_rounding='rtne')


@triton.jit
def _decode(P,S,W,N:tl.constexpr,K:tl.constexpr):
    ns=tl.program_id(0)*64+tl.arange(0,64)
    ks=tl.program_id(1)*32+tl.arange(0,32)
    weight=tl.trans(_weights(P,S,N,ns,ks))
    tl.store(W+ns[:,None]*K+ks[None,:],weight)


@triton.jit
def _matmul(X,P,S,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
            BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    pid=tl.program_id(0);nm=tl.cdiv(M,BM);nn=N//BN
    group=pid//(8*nn);first=group*8;count=tl.minimum(8,nm-first)
    local=pid-group*8*nn;mi=first+local%count;ni=local//count
    rows=mi*BM+tl.arange(0,BM);ns=ni*BN+tl.arange(0,BN)
    inner=tl.arange(0,BK);accumulator=tl.zeros((BM,BN),tl.float32)
    for start in range(K//BK):
        ks=start*BK+inner
        incoming=tl.load(X+rows[:,None]*K+ks[None,:],rows[:,None]<M,other=0)
        weight=_weights(P,S,N,ns,ks)
        accumulator=tl.dot(incoming,weight,accumulator,input_precision='ieee',out_dtype=tl.float32)
    value=tl.cast(accumulator,tl.bfloat16,fp_downcast_rounding='rtne')
    tl.store(Y+rows[:,None]*N+ns[None,:],value,rows[:,None]<M)


def pack(raw,scales):
    import torch
    assert raw.ndim==scales.ndim==2 and raw.dtype==torch.int32 and scales.dtype==torch.bfloat16
    n,k8=raw.shape;k=k8*8
    assert n>0 and n%128==0 and k>0 and k%64==0 and scales.shape==(n,k//32)
    assert raw.is_cuda and raw.device==scales.device and raw.device.index in range(6)
    assert raw.is_contiguous() and scales.is_contiguous()
    packed=torch.empty((k,n//8),device=raw.device,dtype=torch.int32)
    _pack[(k//32,n//64)](raw,packed,n,k,num_warps=4)
    return packed,scales.T.contiguous()


def check(packed,scales):
    import torch
    assert packed.ndim==scales.ndim==2 and packed.dtype==torch.int32 and scales.dtype==torch.bfloat16
    k,n8=packed.shape;n=n8*8
    assert n>0 and n%128==0 and k>0 and k%64==0 and scales.shape==(k//32,n)
    assert packed.is_cuda and packed.device==scales.device and packed.device.index in range(6)
    assert packed.is_contiguous() and scales.is_contiguous()
    return n,k


def decode(packed,scales):
    import torch
    n,k=check(packed,scales)
    output=torch.empty((n,k),device=packed.device,dtype=torch.bfloat16)
    _decode[(n//64,k//32)](packed,scales,output,n,k,num_warps=4,
        enable_fp_fusion=False,enable_reflect_ftz=False)
    return output


def matmul(incoming,packed,scales,*,tile):
    import torch
    assert tuple(tile) in CONFIGS
    n,k=check(packed,scales);bm,bn,bk=tile
    assert incoming.dtype==torch.bfloat16 and incoming.device==packed.device and incoming.ndim==2
    assert incoming.is_contiguous() and incoming.shape[1]==k and 0<incoming.shape[0]<=1024
    m=incoming.shape[0];output=torch.empty((m,n),device=incoming.device,dtype=torch.bfloat16)
    warps,stages=CONFIGS[tuple(tile)]
    _matmul[(triton.cdiv(m,bm)*(n//bn),)](incoming,packed,scales,output,m,n,k,
        BM=bm,BN=bn,BK=bk,num_warps=warps,num_stages=stages,
        enable_fp_fusion=False,enable_reflect_ftz=False)
    return output
