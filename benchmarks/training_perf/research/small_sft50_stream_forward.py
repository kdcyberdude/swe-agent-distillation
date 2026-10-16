"""Prospective causal D512 online primal with streamed short QK contractions.

Uses the online algorithm and retained attribution from
large_sft_dual_flash_forward.py (Triton fused-attention tutorial, MIT).
"""
from functools import lru_cache

SOURCE='''@triton.jit
def forward(Q,K,V,O,LSE,T:tl.constexpr,
            QS:tl.constexpr,QH:tl.constexpr,KS:tl.constexpr,KH:tl.constexpr,
            VS:tl.constexpr,VH:tl.constexpr,
            M:tl.constexpr,N:tl.constexpr,R:tl.constexpr):
    block=tl.program_id(0);head=tl.program_id(1)
    rows=block*M+tl.arange(0,M)
    columns=tl.arange(0,N)
    feature=tl.arange(0,R)
    all_features=tl.arange(0,512)
    maximum=tl.full((M,),-float('inf'),tl.float32)
    denominator=tl.zeros((M,),tl.float32)
    numerator=tl.zeros((M,512),tl.float32)
    for start in range(0,tl.minimum(T,(block+1)*M),N):
        keys=start+columns
        score=tl.zeros((M,N),tl.float32)
        for part in range(512//R):
            d=part*R+feature
            q=tl.load(Q+rows[:,None]*QS+head*QH+d[None,:],rows[:,None]<T,other=0)
            k=tl.load(K+keys[None,:]*KS+head*KH+d[:,None],keys[None,:]<T,other=0)
            score=score+tl.dot(q,k,out_dtype=tl.float16).to(tl.float32)
        score=tl.where((rows[:,None]<T)&(keys[None,:]<T)&(keys[None,:]<=rows[:,None]),score*1.4426950408889634,-float('inf'))
        next_max=tl.maximum(maximum,tl.max(score,1))
        safe_max=tl.where(next_max==-float('inf'),0.,next_max)
        alpha=tl.where(maximum==-float('inf'),0.,tl.exp2(maximum-safe_max))
        probability=tl.exp2(score-safe_max[:,None])
        value=tl.load(V+keys[:,None]*VS+head*VH+all_features[None,:],keys[:,None]<T,other=0)
        partial=tl.dot(probability.to(tl.float16),value,out_dtype=tl.float16).to(tl.float32)
        numerator=numerator*alpha[:,None]+partial
        denominator=denominator*alpha+tl.sum(probability,1)
        maximum=next_max
    divisor=tl.where(rows<T,denominator,1.)
    tl.store(O+rows[:,None]*(8*512)+head*512+all_features[None,:],(numerator/divisor[:,None]).to(tl.bfloat16),rows[:,None]<T)
    tl.store(LSE+head*T+rows,maximum*0.6931471805599453+tl.log(divisor),rows<T)
'''

@lru_cache(maxsize=1)
def kernel():
    import linecache,triton,triton.language as tl
    from types import ModuleType
    name=__file__+':forward';linecache.cache[name]=(len(SOURCE),None,SOURCE.splitlines(True),name)
    m=ModuleType('sft50_stream_forward');m.__dict__.update(triton=triton,tl=tl);exec(compile(SOURCE,name,'exec'),m.__dict__);return m.forward


def forward(torch,q,k,v,*,tile=32,columns=64,warps=8):
    length=q.shape[1]
    q16=q.half();k16=k[:,:,:1].half().expand(-1,-1,8,-1);v16=v[:,:,:1].half().expand(-1,-1,8,-1)
    output=torch.empty((1,length,8,512),device=q.device,dtype=torch.bfloat16)
    lse=torch.empty((1,8,length),device=q.device,dtype=torch.float32)
    kernel()[((length+tile-1)//tile,8)](q16,k16,v16,output,lse,length,*q16.stride()[1:3],*k16.stride()[1:3],*v16.stride()[1:3],tile,columns,64,
        num_warps=warps,num_stages=1,enable_fp_fusion=False)
    return output,lse
