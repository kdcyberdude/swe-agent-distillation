"""Prospective native FP16 accumulation with bounded weight conversion reuse."""
import importlib.util
from pathlib import Path
from functools import lru_cache

spec=importlib.util.spec_from_file_location('sft50_half_cache_parent',Path(__file__).with_name('small_sft50_precast_owned.py'))
parent=importlib.util.module_from_spec(spec);spec.loader.exec_module(parent)
parent.original_source+='''
@triton.jit
def finish(X,Y,S:tl.constexpr,N:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    x=tl.load(X+i,i<N,other=0).to(tl.float32)
    tl.store(Y+i,(x/S).to(tl.bfloat16),i<N)
'''

@lru_cache(maxsize=1)
def finishing():
    import linecache,triton,triton.language as tl
    from types import ModuleType
    name=__file__+':finish';source=parent.original_source;linecache.cache[name]=(len(source),None,source.splitlines(True),name)
    module=ModuleType('sft50_half_finish');module.__dict__.update(triton=triton,tl=tl)
    exec(compile(source,name,'exec'),module.__dict__)
    return module.finish


def linear(torch,inputs,weight,*,block=512,gradient=False):
    assert inputs.is_contiguous() and inputs.dtype==weight.dtype==torch.bfloat16
    x=torch.empty_like(inputs,dtype=torch.float16);scale=65536. if gradient else 1.
    parent.kernels()[1][((x.numel()+2047)//2048,)](inputs,x,scale,x.numel(),2048,num_warps=4)
    before=torch.backends.cuda.matmul.allow_fp16_accumulation
    try:
        torch.backends.cuda.matmul.allow_fp16_accumulation=True
        result=torch.nn.functional.linear(x,parent.converted(weight))
    finally:torch.backends.cuda.matmul.allow_fp16_accumulation=before
    output=torch.empty_like(result,dtype=torch.bfloat16)
    finishing()[((output.numel()+2047)//2048,)](result,output,scale,output.numel(),2048,num_warps=4)
    return output
