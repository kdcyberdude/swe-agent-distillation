"""Centered dual-BF16 local forward over the current query/KV window.

Retain the earlier full-document online arithmetic and its MIT attribution.
Only input/output addressing and range masks change after logit centering.
This operation prototype has no numerical, stage, model or MFU admission.
"""
from functools import lru_cache
from types import FunctionType

try:
    from . import large_sft_dual_flash_forward as parent
except ImportError:
    import large_sft_dual_flash_forward as parent

CENTERING=(
    ('scores=tl.where(legal,scores*1.4426950408889634,-float("inf"))',
     'scores=tl.where(legal,scores,-float("inf"))'),
    ('tl.exp2(maximum-safe_maximum)',
     'tl.exp2((maximum-safe_maximum)*1.4426950408889634)'),
    ('tl.exp2(scores-safe_maximum[:,None])',
     'tl.exp2((scores-safe_maximum[:,None])*1.4426950408889634)'))
RANGES=(
    ('def _kernel(Q,K,V,O,T,QH:', 'def _kernel(Q,K,V,O,T,QS,QROWS,BASE,KTOTAL,QH:'),
    ('    rows=block*M+tl.arange(0,M)\n',
     '    local_rows=block*M+tl.arange(0,M)\n    rows=QS+local_rows\n'),
    ('query=tl.load(Q+head*QH+rows[:,None]*QT+dims[None,:]*QD,\n                  rows[:,None]<T,other=0)',
     'query=tl.load(Q+head*QH+local_rows[:,None]*QT+dims[None,:]*QD,\n                  local_rows[:,None]<QROWS,other=0)'),
    ('first=(tl.maximum(0,block*M-W+1)//N)*N',
     'first=(tl.maximum(0,QS+block*M-W+1)//N)*N'),
    ('last=tl.minimum(T,(block+1)*M)',
     'last=tl.minimum(QS+QROWS,QS+(block+1)*M)'),
    ('key=tl.load(K+kvhead*KH+dims[:,None]*KD+columns[None,:]*KT,\n                    columns[None,:]<T,other=0)',
     'key=tl.load(K+kvhead*KH+dims[:,None]*KD+(columns-BASE)[None,:]*KT,\n                    (columns[None,:]>=BASE)&(columns[None,:]<BASE+KTOTAL),other=0)'),
    ('legal=(rows[:,None]<T)&(columns[None,:]<T)&(columns[None,:]<=rows[:,None])',
     'legal=(local_rows[:,None]<QROWS)&(columns[None,:]>=BASE)&(columns[None,:]<BASE+KTOTAL)&(columns[None,:]<=rows[:,None])'),
    ('value=tl.load(V+kvhead*VH+columns[:,None]*VT+dims[None,:]*VD,\n                      columns[:,None]<T,other=0)',
     'value=tl.load(V+kvhead*VH+(columns-BASE)[:,None]*VT+dims[None,:]*VD,\n                      (columns[:,None]>=BASE)&(columns[:,None]<BASE+KTOTAL),other=0)'),
    ('divisor=tl.where(rows<T,denominator,1.0)',
     'divisor=tl.where(local_rows<QROWS,denominator,1.0)'),
    ('tl.store(O+rows[:,None]*OT+head*OH+dims[None,:]*OD,result,rows[:,None]<T)',
     'tl.store(O+local_rows[:,None]*OT+head*OH+dims[None,:]*OD,result,local_rows[:,None]<QROWS)'))


def source():
    original=parent.KERNEL_SOURCE;changed=original
    for before,after in CENTERING+RANGES:
        assert changed.count(before)==1
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(CENTERING+RANGES):inverse=inverse.replace(after,before,1)
    assert inverse==original,'Only declared centering and range-address changes'
    return changed


@lru_cache(maxsize=1)
def kernel():
    function=FunctionType(parent.bind_kernel.__wrapped__.__code__,
        {**vars(parent),'KERNEL_SOURCE':source(),'__file__':__file__},'kernel')
    return function()


def validate(torch,q,k,v,window,*,start,end,total,base):
    assert window==1024 and total in parent.LENGTHS
    assert all(type(i) is int for i in (start,end,total,base))
    assert 0<=start<total and start%1024==0 and end==min(start+1024,total)
    assert base==max(0,start-1024)
    assert q.shape==(1,32,end-start,256) and k.shape==v.shape==(1,16,end-base,256)
    assert q.dtype==k.dtype==v.dtype==torch.bfloat16
    assert q.device==k.device==v.device and q.device.type=='cuda'
    assert q.device.index==torch.cuda.current_device()
    assert all(t.stride(-1)==1 and min(t.stride())>0 for t in (q,k,v))


def forward(torch,q,k,v,window,*,_start,_end,_total,_base):
    validate(torch,q,k,v,window,start=_start,end=_end,total=_total,base=_base)
    flags=torch.backends.cuda.matmul
    assert torch.are_deterministic_algorithms_enabled() and not torch.is_deterministic_algorithms_warn_only_enabled()
    assert not any((flags.allow_tf32,flags.allow_bf16_reduced_precision_reduction,flags.allow_fp16_reduced_precision_reduction))
    assert torch.utils.deterministic.fill_uninitialized_memory is False
    with torch.no_grad():
        out=torch.empty((1,_end-_start,32,256),device=q.device,dtype=q.dtype)
        kernel()[((q.shape[2]+31)//32,32)](q,k,v,out,_total,_start,q.shape[2],_base,k.shape[2],
            *q.stride()[1:],*k.stride()[1:],*v.stride()[1:],*out.stride()[1:],
            D=256,G=2,W=1024,M=32,N=64,num_warps=8,num_stages=1,
            enable_fp_fusion=False,enable_reflect_ftz=False)
    return out


PRIMARY_SOURCE=parent.PRIMARY_SOURCE
LICENSE_NOTICE=parent.LICENSE_NOTICE
