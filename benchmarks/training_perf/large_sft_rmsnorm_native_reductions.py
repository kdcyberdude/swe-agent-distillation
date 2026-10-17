"""Fuse norm pointwise VJP while retaining original Torch row reductions."""
from functools import lru_cache
from pathlib import Path
from types import FunctionType, ModuleType

try:
    from . import large_sft_rmsnorm as parent
except ImportError:
    import large_sft_rmsnorm as parent

SOURCE = '''@triton.jit
def _pointwise(X,G,W,R,C,DX,H:tl.constexpr,T:tl.constexpr,D:tl.constexpr,
               XB:tl.constexpr,XH:tl.constexpr,XT:tl.constexpr,
               GB:tl.constexpr,GH:tl.constexpr,GT:tl.constexpr,GD:tl.constexpr,
               SCALE:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0)
    col=tl.arange(0,BLOCK)
    xo=(row//(H*T))*XB+((row//T)%H)*XH+(row%T)*XT
    go=(row//(H*T))*GB+((row//T)%H)*GH+(row%T)*GT
    x=tl.load(X+xo+col,col<D,other=0).to(tl.float32)
    g=tl.load(G+go+col*GD,col<D,other=0).to(tl.float32)
    if SCALE:
        w=tl.load(W+col,col<D,other=0).to(tl.float32)
        g=(g*w).to(tl.bfloat16,fp_downcast_rounding="rtne").to(tl.float32)
    r=tl.load(R+row)
    c=tl.load(C+row)
    dx=g*r+c*(2.0*x)
    tl.store(DX+row*D+col,dx.to(tl.bfloat16,fp_downcast_rounding="rtne"),col<D)
'''


@lru_cache(maxsize=1)
def kernel():
    import linecache
    import triton
    import triton.language as tl
    assert triton.__version__ == '3.7.1'
    name = str(Path(__file__).resolve())+':pointwise'
    linecache.cache[name] = (len(SOURCE),None,SOURCE.splitlines(True),name)
    module = ModuleType('native_reduction_norm_vjp')
    module.__file__ = name
    module.__dict__.update(triton=triton,tl=tl)
    exec(compile(SOURCE,name,'exec'),module.__dict__)
    return module._pointwise


def vjp(torch, inputs, weight, incoming):
    assert inputs.ndim in (3,4) and inputs.shape[0] == 1 and inputs.is_cuda
    assert inputs.dtype == incoming.dtype == torch.bfloat16 and incoming.shape == inputs.shape
    assert inputs.shape[-1] in (256,512,5376) and inputs.stride(-1) == 1
    assert weight is None or not weight.requires_grad and weight.dtype == inputs.dtype
    output = torch.empty_like(inputs, memory_format=torch.contiguous_format)
    for start in range(0,inputs.shape[1],1024):
        part = inputs[:,start:start+1024]
        go = incoming[:,start:start+1024]
        x = part.float()
        g = (go*weight).float() if weight is not None else go.float()
        r = torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)
        dr = (g*x).sum(-1,keepdim=True)
        c = ((-.5*dr)*r.pow(3))/part.shape[-1]
        values,heads,tokens,dim,xs = parent.geometry(part)
        gradient,_,_,_,gs = parent.geometry(go)
        local = output[:,start:start+1024]
        kernel()[(part.numel()//dim,)](values,gradient,weight if weight is not None else values,
            r,c,local,heads,tokens,dim,*xs[:3],*gs,weight is not None,
            1 << (dim-1).bit_length(),num_warps=8 if dim==5376 else 4,
            enable_fp_fusion=False,enable_reflect_ftz=False)
    return output


create = FunctionType(parent.create.__code__,{**vars(parent),'vjp':vjp},'create')
binding = FunctionType(parent.binding.__code__,{**vars(parent),'create':create},'binding')
create.__kwdefaults__ = dict(parent.create.__kwdefaults__)
binding.__kwdefaults__ = dict(parent.binding.__kwdefaults__)
