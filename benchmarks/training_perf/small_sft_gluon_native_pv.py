"""Native M64/N64 QK2x4/PV1x8 layouts with four streamed PV128 fragments.

All512 QK features and512 output features remain in one CTA. QK streams
native64-feature chunks; numerator fragments and online equations use F32.
This is an offline resource hypothesis, not a qualified attention provider.
"""
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import mma_v2


@gluon.jit
def score_fragment(Q,K,block,start,head,T:gl.constexpr,QS:gl.constexpr,QH:gl.constexpr,
                   KS:gl.constexpr,KH:gl.constexpr,offset,score):
    qload:gl.constexpr = gl.BlockedLayout([1,8],[4,8],[8,1],[1,0])
    kload:gl.constexpr = gl.BlockedLayout([8,1],[8,4],[1,8],[0,1])
    mma:gl.constexpr = gl.NVMMADistributedLayout([2,0],[2,4],[16,8])
    qr = block*64+gl.arange(0,64,layout=gl.SliceLayout(1,qload))
    qd = offset+gl.arange(0,64,layout=gl.SliceLayout(0,qload))
    kd = offset+gl.arange(0,64,layout=gl.SliceLayout(1,kload))
    kr = start+gl.arange(0,64,layout=gl.SliceLayout(0,kload))
    q = gl.load(Q+qr[:,None]*QS+head*QH+qd[None,:],qr[:,None]<T,other=0)
    k = gl.load(K+kr[None,:]*KS+head*KH+kd[:,None],kr[None,:]<T,other=0)
    q = gl.convert_layout(q,gl.DotOperandLayout(0,mma,2))
    k = gl.convert_layout(k,gl.DotOperandLayout(1,mma,2))
    return mma_v2(q,k,score)


@gluon.jit
def value_fragment(V,start,head,T:gl.constexpr,VS:gl.constexpr,VH:gl.constexpr,offset:gl.constexpr):
    load:gl.constexpr = gl.BlockedLayout([1,4],[1,32],[8,1],[1,0])
    mma:gl.constexpr = gl.NVMMADistributedLayout([2,0],[1,8],[16,8])
    keys = start+gl.arange(0,64,layout=gl.SliceLayout(1,load))
    features = offset+gl.arange(0,128,layout=gl.SliceLayout(0,load))
    value = gl.load(V+keys[:,None]*VS+head*VH+features[None,:],keys[:,None]<T,other=0)
    return gl.convert_layout(value,gl.DotOperandLayout(1,mma,2))


@gluon.jit
def store_fragment(O,numerator,divisor,block,head,T:gl.constexpr,offset:gl.constexpr):
    mma:gl.constexpr = gl.NVMMADistributedLayout([2,0],[1,8],[16,8])
    rows = block*64+gl.arange(0,64,layout=gl.SliceLayout(1,mma))
    features = offset+gl.arange(0,128,layout=gl.SliceLayout(0,mma))
    gl.store(O+rows[:,None]*4096+head*512+features[None,:],
             (numerator/divisor[:,None]).to(gl.bfloat16),rows[:,None]<T)


@gluon.jit
def kernel(Q,K,V,O,LSE,T:gl.constexpr,QS:gl.constexpr,QH:gl.constexpr,
           KS:gl.constexpr,KH:gl.constexpr,VS:gl.constexpr,VH:gl.constexpr):
    qk:gl.constexpr = gl.NVMMADistributedLayout([2,0],[2,4],[16,8])
    pv:gl.constexpr = gl.NVMMADistributedLayout([2,0],[1,8],[16,8])
    block = gl.program_id(0)
    head = gl.program_id(1)
    rows = block*64+gl.arange(0,64,layout=gl.SliceLayout(1,qk))
    columns = gl.arange(0,64,layout=gl.SliceLayout(0,qk))
    maximum = gl.full((64,),-float('inf'),gl.float32,gl.SliceLayout(1,qk))
    denominator = gl.full((64,),0.,gl.float32,gl.SliceLayout(1,qk))
    n0 = gl.full((64,128),0.,gl.float32,pv)
    n1 = gl.full((64,128),0.,gl.float32,pv)
    n2 = gl.full((64,128),0.,gl.float32,pv)
    n3 = gl.full((64,128),0.,gl.float32,pv)
    for start in range(0,gl.minimum(T,(block+1)*64),64):
        keys = start+columns
        score = gl.full((64,64),0.,gl.float32,qk)
        for offset in range(0,512,64):
            score = score_fragment(Q,K,block,start,head,T,QS,QH,KS,KH,offset,score)
        score = gl.where((rows[:,None]<T)&(keys[None,:]<T)&(keys[None,:]<=rows[:,None]),
                         score*1.4426950408889634,-float('inf'))
        next_max = gl.maximum(maximum,gl.max(score,1))
        safe_max = gl.where(next_max==-float('inf'),0.,next_max)
        alpha = gl.where(maximum==-float('inf'),0.,gl.exp2(maximum-safe_max))
        probability = gl.exp2(score-safe_max[:,None])
        denominator = denominator*alpha+gl.sum(probability,1)
        maximum = next_max
        p = gl.convert_layout(probability.to(gl.bfloat16),gl.DotOperandLayout(0,pv,2))
        scale = gl.convert_layout(alpha,gl.SliceLayout(1,pv))
        n0 = mma_v2(p,value_fragment(V,start,head,T,VS,VH,0),n0*scale[:,None])
        n1 = mma_v2(p,value_fragment(V,start,head,T,VS,VH,128),n1*scale[:,None])
        n2 = mma_v2(p,value_fragment(V,start,head,T,VS,VH,256),n2*scale[:,None])
        n3 = mma_v2(p,value_fragment(V,start,head,T,VS,VH,384),n3*scale[:,None])
    divisor = gl.where(rows<T,denominator,1.)
    output_divisor = gl.convert_layout(divisor,gl.SliceLayout(1,pv))
    store_fragment(O,n0,output_divisor,block,head,T,0)
    store_fragment(O,n1,output_divisor,block,head,T,128)
    store_fragment(O,n2,output_divisor,block,head,T,256)
    store_fragment(O,n3,output_divisor,block,head,T,384)
    gl.store(LSE+head*T+rows,maximum*0.6931471805599453+gl.log(divisor),rows<T)


def forward(torch,q,k,v):
    if (q.ndim!=4 or q.shape[0]!=1 or q.shape[2:]!=(8,512)
            or k.shape!=q.shape or v.shape!=q.shape or not 0<q.shape[1]<=32768
            or any(t.dtype!=torch.bfloat16 or t.device!=q.device or t.stride(-1)!=1 for t in (q,k,v))):
        raise ValueError('Fixed BF16 BSHD8 D512 contract required')
    length = q.shape[1]
    output = torch.empty((1,length,8,512),device=q.device,dtype=torch.bfloat16)
    lse = torch.empty((1,8,length),device=q.device,dtype=torch.float32)
    launch = kernel[((length+63)//64,8)](q,k,v,output,lse,length,
        *q.stride()[1:3],*k.stride()[1:3],*v.stride()[1:3],
        num_warps=8,num_stages=1,enable_fp_fusion=False)
    return output,lse,launch
