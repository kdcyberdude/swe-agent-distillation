"""One D512 BF16/F32 primal with explicit register query fragments.

M32/N64, eight warps, four 128-feature QK/PV stages. The four numerator
fragments belong to one CTA; QK is computed once per key tile. This remains
an operation experiment until the original numerical and training gates pass.
"""
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import mma_v2


@gluon.jit
def query_fragment(Q, block, head, T:gl.constexpr, QS:gl.constexpr,
                   QH:gl.constexpr, offset:gl.constexpr):
    load:gl.constexpr = gl.BlockedLayout([1,4],[4,8],[2,4],[1,0])
    mma:gl.constexpr = gl.NVMMADistributedLayout([2,0],[2,4],[16,8])
    rows = block*32+gl.arange(0,32,layout=gl.SliceLayout(1,load))
    features = offset+gl.arange(0,128,layout=gl.SliceLayout(0,load))
    value = gl.load(Q+rows[:,None]*QS+head*QH+features[None,:],rows[:,None]<T,other=0)
    return gl.convert_layout(value,gl.DotOperandLayout(0,mma,2))


@gluon.jit
def key_fragment(K, start, head, T:gl.constexpr, KS:gl.constexpr,
                 KH:gl.constexpr, offset:gl.constexpr):
    load:gl.constexpr = gl.BlockedLayout([1,4],[4,8],[2,4],[1,0])
    mma:gl.constexpr = gl.NVMMADistributedLayout([2,0],[2,4],[16,8])
    keys = start+gl.arange(0,64,layout=gl.SliceLayout(1,load))
    features = offset+gl.arange(0,128,layout=gl.SliceLayout(0,load))
    value = gl.load(K+keys[:,None]*KS+head*KH+features[None,:],keys[:,None]<T,other=0)
    return gl.convert_layout(gl.permute(value,(1,0)),gl.DotOperandLayout(1,mma,2))


@gluon.jit
def value_fragment(V, start, head, T:gl.constexpr, VS:gl.constexpr,
                   VH:gl.constexpr, offset:gl.constexpr):
    load:gl.constexpr = gl.BlockedLayout([1,4],[4,8],[2,4],[1,0])
    mma:gl.constexpr = gl.NVMMADistributedLayout([2,0],[2,4],[16,8])
    keys = start+gl.arange(0,64,layout=gl.SliceLayout(1,load))
    features = offset+gl.arange(0,128,layout=gl.SliceLayout(0,load))
    value = gl.load(V+keys[:,None]*VS+head*VH+features[None,:],keys[:,None]<T,other=0)
    return gl.convert_layout(value,gl.DotOperandLayout(1,mma,2))


@gluon.jit
def store_fragment(O, numerator, divisor, block, head, T:gl.constexpr,
                   offset:gl.constexpr):
    mma:gl.constexpr = gl.NVMMADistributedLayout([2,0],[2,4],[16,8])
    rows = block*32+gl.arange(0,32,layout=gl.SliceLayout(1,mma))
    features = offset+gl.arange(0,128,layout=gl.SliceLayout(0,mma))
    gl.store(O+rows[:,None]*4096+head*512+features[None,:],
             (numerator/divisor[:,None]).to(gl.bfloat16),rows[:,None]<T)


@gluon.jit
def kernel(Q,K,V,O,LSE,T:gl.constexpr,QS:gl.constexpr,QH:gl.constexpr,
           KS:gl.constexpr,KH:gl.constexpr,VS:gl.constexpr,VH:gl.constexpr):
    mma:gl.constexpr = gl.NVMMADistributedLayout([2,0],[2,4],[16,8])
    block = gl.program_id(0)
    head = gl.program_id(1)
    rows = block*32+gl.arange(0,32,layout=gl.SliceLayout(1,mma))
    columns = gl.arange(0,64,layout=gl.SliceLayout(0,mma))
    q0 = query_fragment(Q,block,head,T,QS,QH,0)
    q1 = query_fragment(Q,block,head,T,QS,QH,128)
    q2 = query_fragment(Q,block,head,T,QS,QH,256)
    q3 = query_fragment(Q,block,head,T,QS,QH,384)
    maximum = gl.full((32,),-float('inf'),gl.float32,gl.SliceLayout(1,mma))
    denominator = gl.full((32,),0.,gl.float32,gl.SliceLayout(1,mma))
    n0 = gl.full((32,128),0.,gl.float32,mma)
    n1 = gl.full((32,128),0.,gl.float32,mma)
    n2 = gl.full((32,128),0.,gl.float32,mma)
    n3 = gl.full((32,128),0.,gl.float32,mma)
    for start in range(0,gl.minimum(T,(block+1)*32),64):
        keys = start+columns
        score = gl.full((32,64),0.,gl.float32,mma)
        score = mma_v2(q0,key_fragment(K,start,head,T,KS,KH,0),score)
        score = mma_v2(q1,key_fragment(K,start,head,T,KS,KH,128),score)
        score = mma_v2(q2,key_fragment(K,start,head,T,KS,KH,256),score)
        score = mma_v2(q3,key_fragment(K,start,head,T,KS,KH,384),score)
        score = gl.where((rows[:,None]<T)&(keys[None,:]<T)&(keys[None,:]<=rows[:,None]),
                         score*1.4426950408889634,-float('inf'))
        next_max = gl.maximum(maximum,gl.max(score,1))
        safe_max = gl.where(next_max==-float('inf'),0.,next_max)
        alpha = gl.where(maximum==-float('inf'),0.,gl.exp2(maximum-safe_max))
        probability = gl.exp2(score-safe_max[:,None])
        p = gl.convert_layout(probability.to(gl.bfloat16),gl.DotOperandLayout(0,mma,2))
        n0 = mma_v2(p,value_fragment(V,start,head,T,VS,VH,0),n0*alpha[:,None])
        n1 = mma_v2(p,value_fragment(V,start,head,T,VS,VH,128),n1*alpha[:,None])
        n2 = mma_v2(p,value_fragment(V,start,head,T,VS,VH,256),n2*alpha[:,None])
        n3 = mma_v2(p,value_fragment(V,start,head,T,VS,VH,384),n3*alpha[:,None])
        denominator = denominator*alpha+gl.sum(probability,1)
        maximum = next_max
    divisor = gl.where(rows<T,denominator,1.)
    store_fragment(O,n0,divisor,block,head,T,0)
    store_fragment(O,n1,divisor,block,head,T,128)
    store_fragment(O,n2,divisor,block,head,T,256)
    store_fragment(O,n3,divisor,block,head,T,384)
    gl.store(LSE+head*T+rows,maximum*0.6931471805599453+gl.log(divisor),rows<T)


def forward(torch,q,k,v):
    if (q.ndim!=4 or q.shape[0]!=1 or q.shape[2:]!=(8,512)
            or k.shape!=q.shape or v.shape!=q.shape or not 0<q.shape[1]<=32768
            or any(t.dtype!=torch.bfloat16 or t.device!=q.device or t.stride(-1)!=1 for t in (q,k,v))):
        raise ValueError('Fixed BF16 BSHD8 D512 contract required')
    length = q.shape[1]
    output = torch.empty((1,length,8,512),device=q.device,dtype=torch.bfloat16)
    lse = torch.empty((1,8,length),device=q.device,dtype=torch.float32)
    launch = kernel[((length+31)//32,8)](q,k,v,output,lse,length,
        *q.stride()[1:3],*k.stride()[1:3],*v.stride()[1:3],
        num_warps=8,num_stages=1,enable_fp_fusion=False)
    return output,lse,launch
