"""Native forward with direct BF16/FP32 Triton backward matrix products.

Small output tiles expose more parallelism for the long-K, 512-column VJPs
seen in the profile. Grouped launch ordering reuses operand tiles in L2.
No precision flags, operands, probabilities or logical contractions change.
"""
from functools import lru_cache
import linecache
from pathlib import Path
from types import ModuleType,SimpleNamespace

try:
    from . import large_sft_native_pack_attention as parent
except ImportError:
    import large_sft_native_pack_attention as parent

LENGTHS=parent.LENGTHS
SOURCE='''@triton.jit
def _matmul(A,B,C,M,N,K,AB,AM,AK,BB,BK,BN,
            BM:tl.constexpr,NN:tl.constexpr,KK:tl.constexpr,GROUP:tl.constexpr):
    pid=tl.program_id(0);batch=tl.program_id(1)
    nm=tl.cdiv(M,BM);nn=tl.cdiv(N,NN)
    group=pid//(GROUP*nn);first=group*GROUP
    count=tl.minimum(GROUP,nm-first)
    local=pid-group*GROUP*nn
    mi=first+local%count;ni=local//count
    rows=mi*BM+tl.arange(0,BM);cols=ni*NN+tl.arange(0,NN)
    inner=tl.arange(0,KK)
    accumulator=tl.zeros((BM,NN),tl.float32)
    for start in range(0,tl.cdiv(K,KK)):
        ks=start*KK+inner
        a=tl.load(A+batch*AB+rows[:,None]*AM+ks[None,:]*AK,
                  (rows[:,None]<M)&(ks[None,:]<K),other=0)
        b=tl.load(B+batch*BB+ks[:,None]*BK+cols[None,:]*BN,
                  (ks[:,None]<K)&(cols[None,:]<N),other=0)
        accumulator=tl.dot(a,b,accumulator,input_precision="ieee",out_dtype=tl.float32)
    tl.store(C+batch*M*N+rows[:,None]*N+cols[None,:],accumulator,
             (rows[:,None]<M)&(cols[None,:]<N))
'''


@lru_cache(maxsize=1)
def kernel():
    import triton
    import triton.language as tl
    assert triton.__version__=='3.7.1'
    filename=str(Path(__file__).resolve())+':matmul'
    linecache.cache[filename]=(len(SOURCE),None,SOURCE.splitlines(True),filename)
    module=ModuleType('large_sft_backward_matmul');module.__file__=filename
    module.__dict__.update(triton=triton,tl=tl)
    exec(compile(SOURCE,filename,'exec'),module.__dict__)
    return module._matmul


def bmm(torch,left,right,*,out_dtype):
    assert left.ndim==right.ndim==3 and left.shape[0]==right.shape[0]
    assert left.dtype==right.dtype==torch.bfloat16 and out_dtype==torch.float32
    batches,rows,inner=left.shape;columns=right.shape[-1]
    assert right.shape[-2]==inner
    output=torch.empty((batches,rows,columns),device=left.device,dtype=out_dtype)
    kernel()[(((rows+31)//32)*((columns+63)//64),batches)](
        left,right,output,rows,columns,inner,*left.stride(),*right.stride(),
        BM=32,NN=64,KK=32,GROUP=4,num_warps=4,num_stages=3,
        enable_fp_fusion=False,enable_reflect_ftz=False)
    return output


def create(torch,*,enabled=False):
    if enabled is not True:
        raise ValueError('Explicit Triton matrix-VJP admission required')
    proxy=SimpleNamespace(**{**vars(torch),'bmm':lambda a,b,*,out_dtype:bmm(torch,a,b,out_dtype=out_dtype)})
    core=parent.create(proxy,enabled=True)
    core.forward=parent.create(torch,enabled=True).forward
    core.candidate_arithmetic='Native forward; original BF16/FP32 VJP contractions using grouped32x64x32 Triton matrix tiles; no atomics or precision shortcuts.'
    return core


try:
    from .large_sft_dual_flash_forward import LICENSE_NOTICE
except ImportError:
    from large_sft_dual_flash_forward import LICENSE_NOTICE
