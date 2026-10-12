"""Default-off D512 online GQA8 forward primitive; no autograd/model/router integration."""
import hashlib
import linecache
from pathlib import Path

CORE_SHA='373eebe68a4c1f6959c81ae6c382b65c5c2893d53274a205f5ff9bbb100fb31b'
NVIDIA_SHA='d012f2a7e705592e590630a0df58099ceeb9ef71517c561fc81644c0c9399658'
BM,BN,WARPS,STAGES=16,32,4,1
KERNEL_SOURCE=r"""
import triton
import triton.language as tl

@triton.jit
def _prefill(Q,K,V,M,Y,L,NQ:tl.constexpr,NK:tl.constexpr,HQ:tl.constexpr,
 QS0:tl.constexpr,QS1:tl.constexpr,QS2:tl.constexpr,
 KS0:tl.constexpr,KS1:tl.constexpr,KS2:tl.constexpr,
 MS0:tl.constexpr,MS1:tl.constexpr,MS2:tl.constexpr,MS3:tl.constexpr,
 SCALE:tl.constexpr,BM:tl.constexpr=16,BN:tl.constexpr=32,D:tl.constexpr=512):
    tile=tl.program_id(0);head=tl.program_id(1);batch=tl.program_id(2)
    group=head//8
    rows=tile*BM+tl.arange(0,BM);cols=tl.arange(0,BN);dims=tl.arange(0,D)
    q=tl.load(Q+batch*QS0+head*QS1+rows[:,None]*QS2+dims[None,:],rows[:,None]<NQ,other=0)
    maximum=tl.full((BM,),float('-inf'),tl.float32)
    denominator=tl.zeros((BM,),tl.float32)
    output=tl.zeros((BM,D),tl.float32)
    for block in range(tl.cdiv(NK,BN)):
        keys=block*BN+cols
        k=tl.load(K+batch*KS0+group*KS1+keys[:,None]*KS2+dims[None,:],keys[:,None]<NK,other=0)
        v=tl.load(V+batch*KS0+group*KS1+keys[:,None]*KS2+dims[None,:],keys[:,None]<NK,other=0)
        allowed=tl.load(M+batch*MS0+head*MS1+rows[:,None]*MS2+keys[None,:]*MS3,
            (rows[:,None]<NQ)&(keys[None,:]<NK),other=0)
        scores=tl.dot(q,tl.trans(k),out_dtype=tl.float32)*SCALE
        scores=tl.where(allowed,scores,float('-inf'))
        next_max=tl.maximum(maximum,tl.max(scores,1))
        safe_max=tl.where(next_max==float('-inf'),0.,next_max)
        alpha=tl.where(maximum==float('-inf'),0.,tl.exp(maximum-safe_max))
        probabilities=tl.where(allowed,tl.exp(scores-safe_max[:,None]),0.)
        denominator=denominator*alpha+tl.sum(probabilities,1)
        # Explicit approximation: BF16 P for tensor-core P*V; FP32 accumulator.
        output=output*alpha[:,None]+tl.dot(probabilities.to(tl.bfloat16),v,out_dtype=tl.float32)
        maximum=next_max
    normalized=tl.where(denominator[:,None]>0,output/tl.maximum(denominator[:,None],1.e-30),0.)
    lse=tl.where(denominator>0,maximum+tl.log(tl.maximum(denominator,1.e-30)),float('-inf'))
    base=((batch*HQ+head)*NQ+rows)
    tl.store(Y+base[:,None]*D+dims[None,:],normalized,rows[:,None]<NQ)
    tl.store(L+base,lse,rows<NQ)
"""


def validate_geometry(qshape,kshape,mshape,scale,requires_grad):
    B,H,Q,D=qshape;BK,HK,N,DK=kshape
    assert B in (1,2) and H==32 and D==512 and BK==B and HK==4 and DK==512
    assert 1<=Q<=32768 and 1<=N<=32768 and scale==1.0 and not any(requires_grad)
    assert len(mshape)==4 and mshape[0] in (1,B) and mshape[1] in (1,H) and mshape[2:]==(Q,N)
    return B,H,Q,N


def validate_layout(shape,strides,offset,storage_elements):
    B,H,N,D=shape;s0,s1,s2,s3=strides
    assert D==512 and H in (4,32) and all(type(x) is int and x>0 for x in strides) and s3==1
    assert type(offset) is int and offset>=0 and type(storage_elements) is int and storage_elements>0
    if s2==D and s1%D==0 and s1>=N*D and s0==H*s1:family='BHND'
    elif s1==D and s2==H*D and s0%(H*D)==0 and s0>=N*H*D:family='token_major'
    else:raise AssertionError('Unsupported/overlapping/broadcast QKV layout')
    last=offset+(B-1)*s0+(H-1)*s1+(N-1)*s2+D-1
    assert last<storage_elements,'Logical QKV view exceeds backing storage'
    return dict(family=family,shape=list(shape),stride=list(strides),storage_offset=offset,last_element_index=last)


def create_candidate(torch,triton):
    import triton.language as tl
    assert triton.__version__=='3.7.1'
    assert hashlib.sha256(Path(tl.__file__).with_name('core.py').read_bytes()).hexdigest()==CORE_SHA
    assert hashlib.sha256((Path(triton.__file__).parent/'backends/nvidia/compiler.py').read_bytes()).hexdigest()==NVIDIA_SHA
    filename=str(Path(__file__).resolve())+'::<private_online_GQA8>'
    linecache.cache[filename]=(len(KERNEL_SOURCE),None,KERNEL_SOURCE.splitlines(True),filename)
    scope=dict(__name__='private_D512_online_prefill_v1',__builtins__=__builtins__)
    exec(compile(KERNEL_SOURCE,filename,'exec'),scope)
    def candidate(q,k,v,mask,*,scale=1.0):
        B,H,Q,N=validate_geometry(tuple(q.shape),tuple(k.shape),tuple(mask.shape),scale,
            (q.requires_grad,k.requires_grad,v.requires_grad))
        assert torch.is_grad_enabled() is False,'Forward-only operation; autograd integration held'
        assert tuple(k.shape)==tuple(v.shape) and k.stride()==v.stride()
        assert q.dtype==k.dtype==v.dtype==torch.bfloat16 and mask.dtype==torch.bool
        assert q.is_cuda and q.device==k.device==v.device==mask.device
        assert tuple(torch.cuda.get_device_capability(q.device)) in ((8,9),(12,0))
        assert mask.stride(-1)==1 and all(s>=0 for s in mask.stride())
        candidate.last_layout=[validate_layout(tuple(x.shape),tuple(x.stride()),x.storage_offset(),
            x.untyped_storage().nbytes()//x.element_size()) for x in (q,k,v)]
        out=torch.empty((B,H,Q,512),device=q.device,dtype=q.dtype)
        lse=torch.empty((B,H,Q),device=q.device,dtype=torch.float32)
        ms0=0 if mask.shape[0]==1 else mask.stride(0);ms1=0 if mask.shape[1]==1 else mask.stride(1)
        compiled=scope['_prefill'][(triton.cdiv(Q,BM),H,B)](q,k,v,mask,out,lse,Q,N,H,
            q.stride(0),q.stride(1),q.stride(2),k.stride(0),k.stride(1),k.stride(2),
            ms0,ms1,mask.stride(2),mask.stride(3),scale,BM,BN,num_warps=WARPS,num_stages=STAGES)
        candidate.last_resources=dict(shared_bytes=compiled.metadata.shared,
            registers_per_thread=getattr(compiled,'n_regs',None),spill_count=getattr(compiled,'n_spills',None),
            BM_total_query_rows=BM,BN=BN,warps=WARPS,stages=STAGES)
        assert compiled.metadata.shared<=99*1024,'Actual compiled shared-memory budget on SM89/SM120'
        return out,lse
    return candidate


if __name__=='__main__':
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
