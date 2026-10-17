"""Deterministic local attention VJP with FP32 statistics and dual-BF16 dots.

Native forward/global VJP are retained. Three local passes recompute probabilities
on chip; each query or KV tile has one writer, with no atomics or score matrices.
The online-statistics mechanism follows Triton's MIT fused-attention tutorial;
the incoming-gradient weighted delta and separate high/residual VJPs are required
by this repository's BF16 derivative contract. Fresh qualification is mandatory.
"""
from functools import lru_cache
import linecache
from pathlib import Path
from types import ModuleType

try:
    from . import large_sft_native_pack_attention as parent
except ImportError:
    import large_sft_native_pack_attention as parent

LENGTHS = parent.LENGTHS
M, N = 16, 32
SOURCE = '''@triton.jit
def _statistics(Q,K,V,GO,S,R,Z,T,QH:tl.constexpr,QT:tl.constexpr,
                KH:tl.constexpr,KT:tl.constexpr,GH:tl.constexpr,GT:tl.constexpr,
                M:tl.constexpr,N:tl.constexpr):
    block=tl.program_id(0);head=tl.program_id(1)
    rows=block*M+tl.arange(0,M);d=tl.arange(0,256);lanes=tl.arange(0,N)
    q=tl.load(Q+head*QH+rows[:,None]*QT+d[None,:],rows[:,None]<T,other=0)
    go=tl.load(GO+head*GH+rows[:,None]*GT+d[None,:],rows[:,None]<T,other=0)
    maximum=tl.full((M,),-float("inf"),tl.float32)
    denominator=tl.zeros((M,),tl.float32);numerator=tl.zeros((M,),tl.float32)
    first=(tl.maximum(0,block*M-1023)//N)*N
    last=tl.minimum(T,(block+1)*M)
    for start in range(first,last,N):
        keys=start+lanes
        k=tl.load(K+(head//2)*KH+d[:,None]+keys[None,:]*KT,keys[None,:]<T,other=0)
        v=tl.load(V+(head//2)*KH+d[:,None]+keys[None,:]*KT,keys[None,:]<T,other=0)
        score=tl.dot(q,k,input_precision="ieee",out_dtype=tl.float32)*1.4426950408889634
        dp=tl.dot(go,v,input_precision="ieee",out_dtype=tl.float32)
        legal=(rows[:,None]<T)&(keys[None,:]<T)&(keys[None,:]<=rows[:,None])&(keys[None,:]>rows[:,None]-1024)
        score=tl.where(legal,score,-float("inf"))
        maximum_new=tl.maximum(maximum,tl.max(score,1))
        safe=tl.where(maximum_new==-float("inf"),0.0,maximum_new)
        alpha=tl.where(maximum==-float("inf"),0.0,tl.exp2(maximum-safe))
        p=tl.exp2(score-safe[:,None])
        denominator=denominator*alpha+tl.sum(p,1)
        numerator=numerator*alpha+tl.sum(p*dp,1)
        maximum=maximum_new
    inverse=1.0/denominator
    tl.store(S+head*T+rows,maximum,rows<T)
    tl.store(R+head*T+rows,inverse,rows<T)
    tl.store(Z+head*T+rows,numerator*inverse,rows<T)

@triton.jit
def _query(Q,K,V,GO,S,R,Z,DQ,T,QH:tl.constexpr,QT:tl.constexpr,
           KH:tl.constexpr,KT:tl.constexpr,GH:tl.constexpr,GT:tl.constexpr,
           M:tl.constexpr,N:tl.constexpr):
    block=tl.program_id(0);head=tl.program_id(1)
    rows=block*M+tl.arange(0,M);d=tl.arange(0,256);lanes=tl.arange(0,N)
    q=tl.load(Q+head*QH+rows[:,None]*QT+d[None,:],rows[:,None]<T,other=0)
    go=tl.load(GO+head*GH+rows[:,None]*GT+d[None,:],rows[:,None]<T,other=0)
    maximum=tl.load(S+head*T+rows,rows<T,other=0)
    inverse=tl.load(R+head*T+rows,rows<T,other=0)
    delta=tl.load(Z+head*T+rows,rows<T,other=0)
    high_acc=tl.zeros((M,256),tl.float32);low_acc=tl.zeros((M,256),tl.float32)
    first=(tl.maximum(0,block*M-1023)//N)*N
    last=tl.minimum(T,(block+1)*M)
    for start in range(first,last,N):
        keys=start+lanes
        k=tl.load(K+(head//2)*KH+d[:,None]+keys[None,:]*KT,keys[None,:]<T,other=0)
        v=tl.load(V+(head//2)*KH+d[:,None]+keys[None,:]*KT,keys[None,:]<T,other=0)
        score=tl.dot(q,k,input_precision="ieee",out_dtype=tl.float32)*1.4426950408889634
        dp=tl.dot(go,v,input_precision="ieee",out_dtype=tl.float32)
        legal=(rows[:,None]<T)&(keys[None,:]<T)&(keys[None,:]<=rows[:,None])&(keys[None,:]>rows[:,None]-1024)
        p=tl.where(legal,tl.exp2(score-maximum[:,None])*inverse[:,None],0.0)
        ds=tl.where(rows[:,None]==0,0.0,p*(dp-delta[:,None]))
        high=ds.to(tl.bfloat16,fp_downcast_rounding="rtne")
        residual=tl.inline_asm_elementwise("sub.rn.f32 $0, $1, $2;","=f,f,f",
            [ds,high.to(tl.float32)],dtype=tl.float32,is_pure=True,pack=1)
        low=residual.to(tl.bfloat16,fp_downcast_rounding="rtne")
        high_acc=tl.dot(high,tl.trans(k),high_acc,input_precision="ieee",out_dtype=tl.float32)
        low_acc=tl.dot(low,tl.trans(k),low_acc,input_precision="ieee",out_dtype=tl.float32)
    result=(high_acc+low_acc).to(tl.bfloat16,fp_downcast_rounding="rtne")
    tl.store(DQ+head*T*256+rows[:,None]*256+d[None,:],result,rows[:,None]<T)

@triton.jit
def _key_value(Q,K,V,GO,S,R,Z,DK,DV,T,QH:tl.constexpr,QT:tl.constexpr,
               KH:tl.constexpr,KT:tl.constexpr,GH:tl.constexpr,GT:tl.constexpr,
               M:tl.constexpr,N:tl.constexpr):
    block=tl.program_id(0);kv=tl.program_id(1)
    keys=block*N+tl.arange(0,N);d=tl.arange(0,256);lanes=tl.arange(0,M)
    k=tl.load(K+kv*KH+d[:,None]+keys[None,:]*KT,keys[None,:]<T,other=0)
    v=tl.load(V+kv*KH+d[:,None]+keys[None,:]*KT,keys[None,:]<T,other=0)
    khi=tl.zeros((N,256),tl.float32);klo=tl.zeros((N,256),tl.float32)
    vhi=tl.zeros((N,256),tl.float32);vlo=tl.zeros((N,256),tl.float32)
    first=(block*N//M)*M
    limit=tl.minimum(T,block*N+N+1023)
    last=((limit+M-1)//M)*M
    for step in range(first,last,M):
        start=last-M-(step-first)
        rows=start+lanes
        for sibling in range(2):
            head=kv*2+sibling
            q=tl.load(Q+head*QH+rows[:,None]*QT+d[None,:],rows[:,None]<T,other=0)
            go=tl.load(GO+head*GH+rows[:,None]*GT+d[None,:],rows[:,None]<T,other=0)
            maximum=tl.load(S+head*T+rows,rows<T,other=0)
            inverse=tl.load(R+head*T+rows,rows<T,other=0)
            delta=tl.load(Z+head*T+rows,rows<T,other=0)
            score=tl.dot(q,k,input_precision="ieee",out_dtype=tl.float32)*1.4426950408889634
            dp=tl.dot(go,v,input_precision="ieee",out_dtype=tl.float32)
            legal=(rows[:,None]<T)&(keys[None,:]<T)&(keys[None,:]<=rows[:,None])&(keys[None,:]>rows[:,None]-1024)
            p=tl.where(legal,tl.exp2(score-maximum[:,None])*inverse[:,None],0.0)
            ds=tl.where(rows[:,None]==0,0.0,p*(dp-delta[:,None]))
            dh=ds.to(tl.bfloat16,fp_downcast_rounding="rtne")
            dl=tl.inline_asm_elementwise("sub.rn.f32 $0, $1, $2;","=f,f,f",
                [ds,dh.to(tl.float32)],dtype=tl.float32,is_pure=True,pack=1).to(tl.bfloat16,fp_downcast_rounding="rtne")
            ph=p.to(tl.bfloat16,fp_downcast_rounding="rtne")
            pl=tl.inline_asm_elementwise("sub.rn.f32 $0, $1, $2;","=f,f,f",
                [p,ph.to(tl.float32)],dtype=tl.float32,is_pure=True,pack=1).to(tl.bfloat16,fp_downcast_rounding="rtne")
            khi=tl.dot(tl.trans(dh),q,khi,input_precision="ieee",out_dtype=tl.float32)
            klo=tl.dot(tl.trans(dl),q,klo,input_precision="ieee",out_dtype=tl.float32)
            vhi=tl.dot(tl.trans(ph),go,vhi,input_precision="ieee",out_dtype=tl.float32)
            vlo=tl.dot(tl.trans(pl),go,vlo,input_precision="ieee",out_dtype=tl.float32)
    kp=(khi+klo).to(tl.bfloat16,fp_downcast_rounding="rtne")
    vp=(vhi+vlo).to(tl.bfloat16,fp_downcast_rounding="rtne")
    tl.store(DK+kv*T*256+keys[:,None]*256+d[None,:],kp,keys[:,None]<T)
    tl.store(DV+kv*T*256+keys[:,None]*256+d[None,:],vp,keys[:,None]<T)
'''


@lru_cache(maxsize=1)
def kernels():
    import triton
    import triton.language as tl
    assert triton.__version__ == '3.7.1'
    filename=str(Path(__file__).resolve())+':local_vjp'
    linecache.cache[filename]=(len(SOURCE),None,SOURCE.splitlines(True),filename)
    module=ModuleType('large_sft_local_vjp_kernel');module.__file__=filename
    module.__dict__.update(triton=triton,tl=tl)
    exec(compile(SOURCE,filename,'exec'),module.__dict__)
    return module._statistics,module._query,module._key_value


def key_query_blocks(length,key_start):
    assert key_start%N==0 and 0<=key_start<length
    limit=min(length,key_start+N+1023)
    return range(((limit+M-1)//M)*M-M,(key_start//M)*M-1,-M)


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit fused local-VJP admission required')
    core=parent.create(torch,enabled=True)
    original=core.vjp
    def vjp(q,k,v,go,window):
        if window is None:
            return original(q,k,v,go,window)
        length,dimension,groups=core.validate(q,k,v,go,window=window)
        assert dimension==256 and groups==2 and q.stride(-1)==k.stride(-1)==v.stride(-1)==go.stride(-1)==1
        assert k.stride()==v.stride()
        stats=[torch.empty((32,length),device=q.device,dtype=torch.float32) for _ in range(3)]
        dq=torch.empty(q.shape,device=q.device,dtype=q.dtype)
        dk=torch.empty(k.shape,device=k.device,dtype=k.dtype);dv=torch.empty_like(dk)
        common=(q,k,v,go,*stats)
        strides=(q.stride(1),q.stride(2),k.stride(1),k.stride(2),go.stride(2),go.stride(1))
        first,second,third=kernels()
        options=dict(M=M,N=N,num_warps=8,num_stages=1,enable_fp_fusion=False,enable_reflect_ftz=False)
        with torch.no_grad():
            first[((length+M-1)//M,32)](*common,length,*strides,**options)
            second[((length+M-1)//M,32)](*common,dq,length,*strides,**options)
            third[((length+N-1)//N,16)](*common,dk,dv,length,*strides,**options)
        return dq,dk,dv
    core.vjp=vjp
    core.candidate_arithmetic='Native forward/global VJP; deterministic three-pass local VJP, FP32 online weighted statistics and separate dual-BF16 contractions, single KV/query writers.'
    return core


# The independent online-statistics adaptation retains the tutorial's license.
try:
    from .large_sft_dual_flash_forward import LICENSE_NOTICE, PRIMARY_SOURCE
except ImportError:
    from large_sft_dual_flash_forward import LICENSE_NOTICE, PRIMARY_SOURCE
