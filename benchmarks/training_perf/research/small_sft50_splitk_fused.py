"""Prospective BF16-storage GEMM with short FP16 sums and FP32 recombination."""
from functools import lru_cache

SOURCE = '''@triton.jit
def mm(X,W,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
       XS:tl.constexpr,WS0:tl.constexpr,WS1:tl.constexpr,
       SCALE:tl.constexpr,PART:tl.constexpr,
       BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    rows=tl.program_id(0)*BM+tl.arange(0,BM)
    cols=tl.program_id(1)*BN+tl.arange(0,BN)
    lanes=tl.arange(0,BK)
    result=tl.zeros((BM,BN),tl.float32)
    for group in range(tl.cdiv(K,PART)):
        partial=tl.zeros((BM,BN),tl.float16)
        for index in range(PART//BK):
            inner=group*PART+index*BK+lanes
            x=tl.load(X+rows[:,None]*XS+inner[None,:],(rows[:,None]<M)&(inner[None,:]<K),other=0).to(tl.float32)
            weight=tl.load(W+cols[None,:]*WS0+inner[:,None]*WS1,(cols[None,:]<N)&(inner[:,None]<K),other=0)
            x=(x*SCALE).to(tl.float16)
            partial=tl.dot(x,weight.to(tl.float16),partial,out_dtype=tl.float16)
        result=result+partial.to(tl.float32)
    tl.store(Y+rows[:,None]*N+cols[None,:],(result/SCALE).to(tl.bfloat16),(rows[:,None]<M)&(cols[None,:]<N))
'''

@lru_cache(maxsize=1)
def kernel():
    import linecache,triton,triton.language as tl
    from types import ModuleType
    name=__file__+':mm';linecache.cache[name]=(len(SOURCE),None,SOURCE.splitlines(True),name)
    module=ModuleType('sft50_splitk_mm');module.__dict__.update(triton=triton,tl=tl)
    exec(compile(SOURCE,name,'exec'),module.__dict__)
    return module.mm


def linear(torch,inputs,weight,*,block=512,gradient=False):
    assert inputs.dtype==weight.dtype==torch.bfloat16 and inputs.stride(-1)==1
    rows=inputs.numel()//inputs.shape[-1];inner=inputs.shape[-1];columns=weight.shape[0]
    assert block in (256,512,1024) and inner%block==0
    result=torch.empty((*inputs.shape[:-1],columns),device=inputs.device,dtype=torch.bfloat16)
    kernel()[((rows+63)//64,(columns+63)//64)](inputs,weight,result,rows,columns,inner,
        inputs.stride(-2),*weight.stride(),65536. if gradient else 1.,block,64,64,64,
        num_warps=4,num_stages=2,enable_fp_fusion=False)
    return result
