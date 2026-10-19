"""Skip only exact unit scaling of the native FP32 attention accumulator."""
from functools import lru_cache

import small_sft_forward_resources as parent


CONFIGS={'unit_scale':(64,64,8,512,False)}
native=parent.native


def source():
    original=native().SOURCE
    before='        numerator=tl.dot(probability.to(tl.bfloat16),value,numerator*alpha[:,None])'
    after='''        if tl.sum((alpha!=1.).to(tl.int32),0)>0:
            numerator=numerator*alpha[:,None]
        numerator=tl.dot(probability.to(tl.bfloat16),value,numerator)'''
    assert original.count(before)==1
    changed=original.replace(before,after,1)
    assert changed.replace(after,before,1)==original
    return changed


@lru_cache(maxsize=1)
def kernel():
    import linecache
    from types import ModuleType
    import triton
    import triton.language as tl
    text=source();name=__file__+':kernel'
    linecache.cache[name]=(len(text),None,text.splitlines(True),name)
    module=ModuleType('forward_unit_scale_kernel')
    module.__dict__.update(triton=triton,tl=tl)
    exec(compile(text,name,'exec'),module.__dict__)
    return module.forward


def forward(torch,query,key,value,*,case):
    assert case=='unit_scale'
    length=query.shape[1]
    assert query.shape[0]==1 and query.shape[2:]==(8,512) and 0<length<=32768
    assert key.shape==value.shape==query.shape
    assert all(t.dtype==torch.bfloat16 and t.device==query.device and t.stride(-1)==1 for t in (query,key,value))
    output=torch.empty_like(query,memory_format=torch.contiguous_format)
    lse=torch.empty((1,8,length),device=query.device,dtype=torch.float32)
    launch=kernel()[((length+63)//64,8)](query,key,value,output,lse,length,
        *query.stride()[1:3],*key.stride()[1:3],*value.stride()[1:3],64,64,64,
        num_warps=8,num_stages=1,enable_fp_fusion=False)
    return output,lse,launch
