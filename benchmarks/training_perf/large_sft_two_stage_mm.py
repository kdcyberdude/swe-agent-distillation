"""Experimental BF16 operands, short FP16 MMA sums, FP32 register accumulation.

Based on the two-stage accumulation idea documented by Sam Patterson:
https://www.spatters.ca/two-stage-fp16-mma
Power-of-two scaling and conversion occur before each short dot; no global
partial-sum buffers or changes to process-wide precision flags are required.
This changes arithmetic and requires the original FP64 gates before use.
"""
from functools import lru_cache
import linecache
from pathlib import Path
from types import ModuleType

TILES = ((32,64,32),(64,128,32))
SOURCE = '''@triton.jit
def _matmul(A,B,C,AS,BS,M,N,K,AM,AK,BK,BN,
            BM:tl.constexpr,NN:tl.constexpr,KK:tl.constexpr):
    pid=tl.program_id(0)
    nm=tl.cdiv(M,BM);nn=tl.cdiv(N,NN)
    group=pid//(8*nn);first=group*8
    count=tl.minimum(8,nm-first)
    local=pid-group*8*nn
    mi=first+local%count;ni=local//count
    rows=mi*BM+tl.arange(0,BM);cols=ni*NN+tl.arange(0,NN)
    inner=tl.arange(0,KK)
    ls=tl.load(AS);rs=tl.load(BS)
    accumulator=tl.zeros((BM,NN),tl.float32)
    for start in range(0,tl.cdiv(K,KK)):
        ks=start*KK+inner
        a=tl.load(A+rows[:,None]*AM+ks[None,:]*AK,
                  (rows[:,None]<M)&(ks[None,:]<K),other=0)
        b=tl.load(B+ks[:,None]*BK+cols[None,:]*BN,
                  (ks[:,None]<K)&(cols[None,:]<N),other=0)
        ah=(a.to(tl.float32)*ls).to(tl.float16)
        bh=(b.to(tl.float32)*rs).to(tl.float16)
        partial=tl.dot(ah,bh,tl.zeros((BM,NN),tl.float16),out_dtype=tl.float16)
        accumulator=accumulator+partial.to(tl.float32)
    value=accumulator/(ls*rs)
    tl.store(C+rows[:,None]*N+cols[None,:],value,
             (rows[:,None]<M)&(cols[None,:]<N))
'''


@lru_cache(maxsize=1)
def kernel():
    import triton
    import triton.language as tl
    assert triton.__version__ == '3.7.1'
    filename = str(Path(__file__).resolve())+':matmul'
    linecache.cache[filename] = (len(SOURCE),None,SOURCE.splitlines(True),filename)
    module = ModuleType('large_sft_two_stage_mm_kernel')
    module.__file__ = filename
    module.__dict__.update(triton=triton,tl=tl)
    exec(compile(SOURCE,filename,'exec'),module.__dict__)
    return module._matmul


def operand_scale(torch,value):
    maximum = value.abs().amax().float().clamp_min(torch.finfo(torch.float32).tiny)
    return torch.exp2(torch.floor(torch.log2(.5/maximum)))


def matmul(torch,left,right,right_scale,*,tile,record=None):
    assert tuple(tile) in TILES
    assert left.dtype == right.dtype == torch.bfloat16 and right.ndim == 2
    shape = left.shape
    matrix = left.reshape(-1,shape[-1])
    rows,inner = matrix.shape
    assert right.shape[0] == inner
    columns = right.shape[1]
    output = torch.empty((rows,columns),device=left.device,dtype=left.dtype)
    left_scale = operand_scale(torch,matrix)
    bm,bn,bk = tile
    compiled = kernel()[(((rows+bm-1)//bm)*((columns+bn-1)//bn),)](
        matrix,right,output,left_scale,right_scale,rows,columns,inner,
        *matrix.stride(),*right.stride(),BM=bm,NN=bn,KK=bk,
        num_warps=4,num_stages=3,enable_fp_fusion=False,enable_reflect_ftz=False)
    if record is not None:
        record(compiled,(rows,columns,inner))
    return output.reshape(*shape[:-1],columns)
