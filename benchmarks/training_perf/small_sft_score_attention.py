"""Native global primal with fused BF16 score packing and FP32 K/V accumulation.

The fixed E2B D512 backward streams causal query prefixes. It avoids FP32
score/dP buffers and separate K/V GEMM-result/add passes. The original per-head
BF16 cast and HF repeat-KV gradient reduction remain in the parent provider.
"""
import ctypes as C
from functools import lru_cache
import importlib.util
from pathlib import Path

SOURCE = '''@triton.jit
def pack_qk(Q,K,V,G,LSE,DELTA,P,DS,N:tl.constexpr,M:tl.constexpr,KLEN:tl.constexpr,
            START:tl.constexpr,QS:tl.constexpr,QH:tl.constexpr,KS:tl.constexpr,KH:tl.constexpr,
            VS:tl.constexpr,VH:tl.constexpr,GS:tl.constexpr,GH:tl.constexpr,LS:tl.constexpr,
            BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    rows=tl.program_id(0)*BM+tl.arange(0,BM)
    cols=tl.program_id(1)*BN+tl.arange(0,BN)
    head=tl.program_id(2)
    features=tl.arange(0,BK)
    score=tl.full((BM,BN),0.,tl.float32)
    dp=tl.full((BM,BN),0.,tl.float32)
    for block in range(512//BK):
        d=block*BK+features
        q=tl.load(Q+(START+rows[:,None])*QS+head*QH+d[None,:],rows[:,None]<M,other=0)
        k=tl.load(K+cols[None,:]*KS+head*KH+d[:,None],cols[None,:]<KLEN,other=0)
        g=tl.load(G+(START+rows[:,None])*GS+head*GH+d[None,:],rows[:,None]<M,other=0)
        v=tl.load(V+cols[None,:]*VS+head*VH+d[:,None],cols[None,:]<KLEN,other=0)
        score=tl.dot(q,k,score)
        dp=tl.dot(g,v,dp)
    lse=tl.load(LSE+head*LS+START+rows,rows<M,other=0)
    delta=tl.load(DELTA+head*N+START+rows,rows<M,other=0)
    p=tl.exp(score-lse[:,None])
    p=tl.where(cols[None,:]<=START+rows[:,None],p,0.)
    ds=p*(dp-delta[:,None])
    offset=head*M*KLEN+rows[:,None]*KLEN+cols[None,:]
    live=(rows[:,None]<M)&(cols[None,:]<KLEN)
    tl.store(P+offset,p.to(tl.bfloat16),live)
    tl.store(DS+offset,ds.to(tl.bfloat16),live)
'''


@lru_cache(maxsize=1)
def kernel():
    import linecache
    from types import ModuleType
    import triton
    import triton.language as tl
    name = str(__file__) + ':kernel'
    linecache.cache[name] = (len(SOURCE), None, SOURCE.splitlines(True), name)
    module = ModuleType('small_sft_score_kernel')
    module.__file__ = name
    module.__dict__.update(triton=triton, tl=tl)
    exec(compile(SOURCE, name, 'exec'), module.__dict__)
    return module.pack_qk


@lru_cache(maxsize=1)
def _cublas(torch):
    # Use the same CUDA 13 library as this workstation's pinned Torch runtime.
    path = Path(torch.__file__).parents[1] / 'nvidia/cu13/lib/libcublas.so.13'
    library = C.CDLL(str(path))
    integer, pointer, stride = C.c_int, C.c_void_p, C.c_longlong
    library.cublasGemmStridedBatchedEx.argtypes = [
        pointer, integer, integer, integer, integer, integer,
        pointer, pointer, integer, integer, stride,
        pointer, integer, integer, stride, pointer, pointer,
        integer, integer, stride, integer, integer, integer]
    library.cublasGemmStridedBatchedEx.restype = integer
    return library


def _accumulate(torch, output, left, right):
    # Row-major output += left.T @ right; cuBLAS sees output.T = right.T @ left.
    alpha, beta = C.c_float(1.), C.c_float(1.)
    status = _cublas(torch).cublasGemmStridedBatchedEx(
        torch.cuda.current_blas_handle(), 0, 1,
        right.shape[2], left.shape[2], left.shape[1],
        C.byref(alpha), right.data_ptr(), 14, right.stride(1), right.stride(0),
        left.data_ptr(), 14, left.stride(1), left.stride(0), C.byref(beta),
        output.data_ptr(), 0, output.stride(1), output.stride(0),
        left.shape[0], 68, 99)  # BF16 inputs, FP32 output/compute, tensor-op GEMM.
    if status:
        raise RuntimeError(f'cuBLAS FP32 accumulation failed: {status}')


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit fused global score admission required')
    path = Path(__file__).with_name('small_sft_bmm_attention.py')
    spec = importlib.util.spec_from_file_location('small_sft_score_parent', path)
    parent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parent)

    group_heads = 1

    def vjp(torch,incoming,query,key,value,output,lse):
        if incoming.stride(-1)!=1:incoming=incoming.contiguous()
        length=query.shape[1]
        full_q=query.transpose(1,2).squeeze(0)
        dq=torch.empty_like(full_q,memory_format=torch.contiguous_format)
        dk_all=torch.empty_like(dq);dv_all=torch.empty_like(dq)
        for head in range(0,8,group_heads):
            stop=head+group_heads
            qg,kg,vg,gg,og=[t[:,:,head:stop] for t in (query,key,value,incoming,output)]
            local_lse=lse[:,head:stop]
            delta=torch.empty((group_heads,length),device=query.device,dtype=torch.float32)
            parent.kernels()[0][((length+15)//16,group_heads)](og,gg,delta,length,
                *og.stride()[1:3],*gg.stride()[1:3],16,num_warps=4,enable_fp_fusion=False)
            q,k,v,g=[t.transpose(1,2).squeeze(0) for t in (qg,kg,vg,gg)]
            dk=torch.zeros_like(k,dtype=torch.float32,memory_format=torch.contiguous_format)
            dv=torch.zeros_like(dk)
            for start in range(0,length,1024):
                end=min(start+1024,length);rows=end-start
                p=torch.empty((group_heads,rows,end),device=query.device,dtype=torch.bfloat16)
                ds=torch.empty_like(p)
                kernel()[((rows+63)//64,(end+63)//64,group_heads)](
                    qg,kg,vg,gg,local_lse,delta,p,ds,length,rows,end,start,
                    *qg.stride()[1:3],*kg.stride()[1:3],*vg.stride()[1:3],*gg.stride()[1:3],
                    local_lse.stride(1),64,64,64,num_warps=4,num_stages=2,enable_fp_fusion=False)
                dq[head:stop,start:end].copy_(torch.bmm(ds,k[:,:end]))
                _accumulate(torch,dk[:,:end],ds,q[:,start:end])
                _accumulate(torch,dv[:,:end],p,g[:,start:end])
                del p,ds
            dk_all[head:stop].copy_(dk);dv_all[head:stop].copy_(dv)
            del dk,dv,delta
        return tuple(t.unsqueeze(0).transpose(1,2) for t in (dq,dk_all,dv_all))

    parent._vjp = vjp
    return parent.create(torch, enabled=True)
