"""Prospective short FP16 sums with one active layer's converted weights."""
from collections import OrderedDict
import importlib.util
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('sft50_precast_base',HERE/'small_sft50_splitk_fused.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
base.__file__=__file__
base.SOURCE=base.SOURCE.replace('x=(x*SCALE).to(tl.float16)','x=x.to(tl.float16)')
base.SOURCE+='''
@triton.jit
def convert(X,Y,S:tl.constexpr,N:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    x=tl.load(X+i,i<N,other=0).to(tl.float32)
    tl.store(Y+i,(x*S).to(tl.float16),i<N)
'''
# Keep both JIT functions in the same isolated source module.
original_source=base.SOURCE
from functools import lru_cache
@lru_cache(maxsize=1)
def kernels():
    import linecache,triton,triton.language as tl
    from types import ModuleType
    name=__file__+':precast';linecache.cache[name]=(len(original_source),None,original_source.splitlines(True),name)
    module=ModuleType('sft50_precast');module.__dict__.update(triton=triton,tl=tl)
    exec(compile(original_source,name,'exec'),module.__dict__)
    return module.mm,module.convert

WEIGHTS=OrderedDict()
def converted(weight):
    key=(weight.data_ptr(),weight._version)
    if key in WEIGHTS:
        shape,stride,value,source=WEIGHTS.pop(key)
        if tuple(weight.shape)==shape and tuple(weight.stride())==stride:result=value
        elif tuple(weight.shape)==shape[::-1] and tuple(weight.stride())==stride[::-1]:result=value.T
        else:raise ValueError('Only native matrix and transpose views supported')
        WEIGHTS[key]=(shape,stride,value,source)
        return result
    value=weight.half()
    WEIGHTS[key]=(tuple(weight.shape),tuple(weight.stride()),value,weight)
    while len(WEIGHTS)>3:WEIGHTS.popitem(last=False)
    return value


def linear(torch,inputs,weight,*,block=512,gradient=False):
    assert inputs.dtype==weight.dtype==torch.bfloat16 and inputs.stride(-1)==1
    rows=inputs.numel()//inputs.shape[-1];inner=inputs.shape[-1];columns=weight.shape[0]
    assert block in (256,512,1024)
    x=torch.empty_like(inputs,dtype=torch.float16,memory_format=torch.contiguous_format)
    mm,convert=kernels();scale=65536. if gradient else 1.
    convert[((x.numel()+2047)//2048,)](inputs,x,scale,x.numel(),2048,num_warps=4)
    w=converted(weight)
    result=torch.empty((*inputs.shape[:-1],columns),device=inputs.device,dtype=torch.bfloat16)
    mm[((rows+127)//128,(columns+127)//128)](x,w,result,rows,columns,inner,
        x.stride(-2),*w.stride(),scale,block,128,128,64,
        num_warps=8,num_stages=2,enable_fp_fusion=False)
    return result
