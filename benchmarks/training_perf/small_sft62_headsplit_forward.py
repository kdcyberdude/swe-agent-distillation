"""One SM89 D512 primal: two D256 warp groups, no duplicated QK/PV work.

Half of Q stays in registers and half in32KiB shared memory. The eight
numerator fragments jointly cover every output coordinate exactly once.
"""
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import mma_v2


@gluon.jit
def query_fragment(Q, block, head, T:gl.constexpr, QS:gl.constexpr, QH:gl.constexpr,
                   offset:gl.constexpr, SHARED:gl.constexpr):
    load:gl.constexpr = gl.BlockedLayout([1,1,4], [1,4,8], [2,4,1], [2,1,0])
    mma:gl.constexpr = gl.NVMMADistributedLayout([2,0], [2,4,1], [16,8])
    groups = gl.arange(0,2,layout=gl.SliceLayout(1,gl.SliceLayout(2,load)))
    rows = block*64+gl.arange(0,64,layout=gl.SliceLayout(0,gl.SliceLayout(2,load)))
    features = offset+gl.arange(0,32,layout=gl.SliceLayout(0,gl.SliceLayout(1,load)))
    value = gl.load(Q+rows[None,:,None]*QS+head*QH+groups[:,None,None]*256+features[None,None,:],
                    rows[None,:,None]<T, other=0)
    if SHARED:
        return gl.allocate_shared_memory(gl.bfloat16, (2,64,32),
            gl.SwizzledSharedLayout(8,1,8,[2,1,0]), value)
    return gl.convert_layout(value,gl.DotOperandLayout(0,mma,2))


@gluon.jit
def key_fragment(K, start, head, T:gl.constexpr, KS:gl.constexpr, KH:gl.constexpr, offset:gl.constexpr):
    load:gl.constexpr = gl.BlockedLayout([1,4,1], [1,8,4], [2,1,4], [1,2,0])
    mma:gl.constexpr = gl.NVMMADistributedLayout([2,0], [2,4,1], [16,8])
    groups = gl.arange(0,2,layout=gl.SliceLayout(1,gl.SliceLayout(2,load)))
    features = offset+gl.arange(0,32,layout=gl.SliceLayout(0,gl.SliceLayout(2,load)))
    keys = start+gl.arange(0,64,layout=gl.SliceLayout(0,gl.SliceLayout(1,load)))
    value = gl.load(K+keys[None,None,:]*KS+head*KH+groups[:,None,None]*256+features[None,:,None],
                    keys[None,None,:]<T, other=0)
    return gl.convert_layout(value,gl.DotOperandLayout(1,mma,2))


@gluon.jit
def value_fragment(V, start, head, T:gl.constexpr, VS:gl.constexpr, VH:gl.constexpr, offset:gl.constexpr):
    load:gl.constexpr = gl.BlockedLayout([1,1,4], [1,4,8], [2,4,1], [2,1,0])
    mma:gl.constexpr = gl.NVMMADistributedLayout([2,0], [2,4,1], [16,8])
    groups = gl.arange(0,2,layout=gl.SliceLayout(1,gl.SliceLayout(2,load)))
    keys = start+gl.arange(0,64,layout=gl.SliceLayout(0,gl.SliceLayout(2,load)))
    features = offset+gl.arange(0,32,layout=gl.SliceLayout(0,gl.SliceLayout(1,load)))
    value = gl.load(V+keys[None,:,None]*VS+head*VH+groups[:,None,None]*256+features[None,None,:],
                    keys[None,:,None]<T, other=0)
    return gl.convert_layout(value,gl.DotOperandLayout(1,mma,2))


@gluon.jit
def store_fragment(O, numerator, divisor, block, head, T:gl.constexpr, offset:gl.constexpr):
    mma:gl.constexpr = gl.NVMMADistributedLayout([2,0], [2,4,1], [16,8])
    groups = gl.arange(0,2,layout=gl.SliceLayout(1,gl.SliceLayout(2,mma)))
    rows = block*64+gl.arange(0,64,layout=gl.SliceLayout(0,gl.SliceLayout(2,mma)))
    features = offset+gl.arange(0,32,layout=gl.SliceLayout(0,gl.SliceLayout(1,mma)))
    row_layout:gl.constexpr = gl.SliceLayout(0,gl.SliceLayout(2,mma))
    denominator = gl.convert_layout(divisor,row_layout)[None,:,None]
    gl.store(O+rows[None,:,None]*4096+head*512+groups[:,None,None]*256+features[None,None,:],
        (numerator/denominator).to(gl.bfloat16), rows[None,:,None]<T)


@gluon.jit
def kernel(Q,K,V,O,LSE,T:gl.constexpr,QS:gl.constexpr,QH:gl.constexpr,
           KS:gl.constexpr,KH:gl.constexpr,VS:gl.constexpr,VH:gl.constexpr):
    mma:gl.constexpr = gl.NVMMADistributedLayout([2,0], [2,4,1], [16,8])
    score_layout:gl.constexpr = gl.SliceLayout(0,mma)
    row_layout:gl.constexpr = gl.SliceLayout(1,score_layout)
    alpha_layout:gl.constexpr = gl.SliceLayout(0,gl.SliceLayout(2,mma))
    block = gl.program_id(0); head = gl.program_id(1)
    rows = block*64+gl.arange(0,64,layout=row_layout)
    columns = gl.arange(0,64,layout=gl.SliceLayout(0,score_layout))
    q0 = query_fragment(Q,block,head,T,QS,QH,0,False)
    q1 = query_fragment(Q,block,head,T,QS,QH,32,False)
    q2 = query_fragment(Q,block,head,T,QS,QH,64,False)
    q3 = query_fragment(Q,block,head,T,QS,QH,96,False)
    q4 = query_fragment(Q,block,head,T,QS,QH,128,True)
    q5 = query_fragment(Q,block,head,T,QS,QH,160,True)
    q6 = query_fragment(Q,block,head,T,QS,QH,192,True)
    q7 = query_fragment(Q,block,head,T,QS,QH,224,True)
    maximum = gl.full((64,),-float('inf'),gl.float32,row_layout)
    denominator = gl.full((64,),0.,gl.float32,row_layout)
    n0 = gl.full((2,64,32),0.,gl.float32,mma)
    n1 = gl.full((2,64,32),0.,gl.float32,mma)
    n2 = gl.full((2,64,32),0.,gl.float32,mma)
    n3 = gl.full((2,64,32),0.,gl.float32,mma)
    n4 = gl.full((2,64,32),0.,gl.float32,mma)
    n5 = gl.full((2,64,32),0.,gl.float32,mma)
    n6 = gl.full((2,64,32),0.,gl.float32,mma)
    n7 = gl.full((2,64,32),0.,gl.float32,mma)
    for start in range(0,gl.minimum(T,(block+1)*64),64):
        partial = gl.full((2,64,64),0.,gl.float32,mma)
        partial = mma_v2(q0,key_fragment(K,start,head,T,KS,KH,0),partial)
        partial = mma_v2(q1,key_fragment(K,start,head,T,KS,KH,32),partial)
        partial = mma_v2(q2,key_fragment(K,start,head,T,KS,KH,64),partial)
        partial = mma_v2(q3,key_fragment(K,start,head,T,KS,KH,96),partial)
        partial = mma_v2(q4.load(gl.DotOperandLayout(0,mma,2)),key_fragment(K,start,head,T,KS,KH,128),partial)
        partial = mma_v2(q5.load(gl.DotOperandLayout(0,mma,2)),key_fragment(K,start,head,T,KS,KH,160),partial)
        partial = mma_v2(q6.load(gl.DotOperandLayout(0,mma,2)),key_fragment(K,start,head,T,KS,KH,192),partial)
        partial = mma_v2(q7.load(gl.DotOperandLayout(0,mma,2)),key_fragment(K,start,head,T,KS,KH,224),partial)
        score = gl.sum(partial,0)
        keys = start+columns
        score = gl.where((rows[:,None]<T)&(keys[None,:]<T)&(keys[None,:]<=rows[:,None]),
            score*1.4426950408889634,-float('inf'))
        next_max = gl.maximum(maximum,gl.max(score,1))
        safe_max = gl.where(next_max==-float('inf'),0.,next_max)
        alpha = gl.where(maximum==-float('inf'),0.,gl.exp2(maximum-safe_max))
        probability = gl.exp2(score-safe_max[:,None])
        denominator = denominator*alpha+gl.sum(probability,1)
        maximum = next_max
        p = gl.convert_layout(gl.broadcast_to(probability.to(gl.bfloat16)[None,:,:],(2,64,64)),
            gl.DotOperandLayout(0,mma,2))
        scale = gl.convert_layout(alpha,alpha_layout)[None,:,None]
        n0 = mma_v2(p,value_fragment(V,start,head,T,VS,VH,0),n0*scale)
        n1 = mma_v2(p,value_fragment(V,start,head,T,VS,VH,32),n1*scale)
        n2 = mma_v2(p,value_fragment(V,start,head,T,VS,VH,64),n2*scale)
        n3 = mma_v2(p,value_fragment(V,start,head,T,VS,VH,96),n3*scale)
        n4 = mma_v2(p,value_fragment(V,start,head,T,VS,VH,128),n4*scale)
        n5 = mma_v2(p,value_fragment(V,start,head,T,VS,VH,160),n5*scale)
        n6 = mma_v2(p,value_fragment(V,start,head,T,VS,VH,192),n6*scale)
        n7 = mma_v2(p,value_fragment(V,start,head,T,VS,VH,224),n7*scale)
    divisor = gl.where(rows<T,denominator,1.)
    store_fragment(O,n0,divisor,block,head,T,0)
    store_fragment(O,n1,divisor,block,head,T,32)
    store_fragment(O,n2,divisor,block,head,T,64)
    store_fragment(O,n3,divisor,block,head,T,96)
    store_fragment(O,n4,divisor,block,head,T,128)
    store_fragment(O,n5,divisor,block,head,T,160)
    store_fragment(O,n6,divisor,block,head,T,192)
    store_fragment(O,n7,divisor,block,head,T,224)
    gl.store(LSE+head*T+rows,maximum*0.6931471805599453+gl.log(divisor),rows<T)


def forward(torch,q,k,v):
    if (q.ndim!=4 or q.shape[0]!=1 or q.shape[2:]!=(8,512) or not 0<q.shape[1]<=32768
            or any(t.shape!=q.shape or t.dtype!=torch.bfloat16 or t.device!=q.device
                   or t.stride(-1)!=1 for t in (q,k,v))):
        raise ValueError('Original naturalT BF16 BSHD8 D512 required')
    length = q.shape[1]
    y = torch.empty(q.shape,device=q.device,dtype=torch.bfloat16)
    lse = torch.empty((1,8,length),device=q.device,dtype=torch.float32)
    launch = kernel[((length+63)//64,8)](q,k,v,y,lse,length,
        *q.stride()[1:3],*k.stride()[1:3],*v.stride()[1:3],
        num_warps=8,num_stages=1,enable_fp_fusion=False)
    return y,lse,launch
