"""Component-only RMS/residual fusion with the original BF16 boundaries."""
from functools import lru_cache

import small_sft_rmsnorm as parent


EDITS = [
    ('def forward(X,W,Y,S,R,H:tl.constexpr', 'def forward(X,W,Y,S,R,SKIP,POST:tl.constexpr,H:tl.constexpr'),
    ('    tl.store(Y+row*D+col,y.to(tl.bfloat16,fp_downcast_rounding="rtne"),col<D)',
     '''    rounded=y.to(tl.bfloat16,fp_downcast_rounding="rtne")
    if POST:
        skip=tl.load(SKIP+row*D+col,col<D,other=0).to(tl.float32)
        rounded=(rounded.to(tl.float32)+skip).to(tl.bfloat16,fp_downcast_rounding="rtne")
    tl.store(Y+row*D+col,rounded,col<D)'''),
    ('def backward(G,X,W,S,R,DX,H:tl.constexpr',
     'def backward(G,X,W,S,R,DX,SKIP,HAS_SKIP:tl.constexpr,SB:tl.constexpr,SH:tl.constexpr,ST:tl.constexpr,SD:tl.constexpr,H:tl.constexpr'),
    ('    tl.store(DX+row*D+col,dx.to(tl.bfloat16,fp_downcast_rounding="rtne"),col<D)',
     '''    rounded=dx.to(tl.bfloat16,fp_downcast_rounding="rtne")
    if HAS_SKIP:
        so=(row//(H*T))*SB+((row//T)%H)*SH+(row%T)*ST
        skip=tl.load(SKIP+so+col*SD,col<D,other=0).to(tl.float32)
        rounded=(rounded.to(tl.float32)+skip).to(tl.bfloat16,fp_downcast_rounding="rtne")
    tl.store(DX+row*D+col,rounded,col<D)'''),
]


def source():
    result = parent.KERNELS
    for before,after in EDITS:
        assert result.count(before)==1,before
        result = result.replace(before,after,1)
    inverse = result
    for before,after in reversed(EDITS):inverse = inverse.replace(after,before,1)
    assert inverse==parent.KERNELS
    return result


@lru_cache(maxsize=1)
def kernels():
    import linecache
    from types import ModuleType
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
    text = source()
    name = __file__+':kernels'
    linecache.cache[name] = (len(text),None,text.splitlines(True),name)
    module = ModuleType('small_sft_residual_rms_kernels')
    module.__file__ = name
    module.__dict__.update(triton=triton,tl=tl,libdevice=libdevice)
    exec(compile(text,name,'exec'),module.__dict__)
    return module.forward,module.backward


def create(torch,*,enabled=False):
    if enabled is not True:raise ValueError('Explicit component admission required')

    class ResidualRMS(torch.autograd.Function):
        @staticmethod
        def forward(ctx,inputs,weight,residual,post):
            ctx.set_materialize_grads(False)
            x,h,t,d,xs = parent.geometry(inputs)
            rows = inputs.numel()//d
            output = torch.empty_like(inputs,memory_format=torch.contiguous_format)
            stats = [torch.empty(rows,device=inputs.device,dtype=torch.float32) for _ in range(2)]
            kernels()[0][(rows,)](x,weight,output,*stats,residual if post else x,post,
                h,t,d,*xs[:3],True,1e-6,1<<(d-1).bit_length(),num_warps=4,enable_fp_fusion=False)
            ctx.save_for_backward(inputs,weight,*stats)
            ctx.post = post
            return output if post else (output,inputs)

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx,incoming,skip_incoming=None):
            if incoming is None:return skip_incoming,None,None,None
            inputs,weight,stat,rstd = ctx.saved_tensors
            x,h,t,d,xs = parent.geometry(inputs)
            g,_,_,_,gs = parent.geometry(incoming)
            skip,_,_,_,ss = parent.geometry(skip_incoming if skip_incoming is not None else incoming)
            output = torch.empty_like(inputs,memory_format=torch.contiguous_format)
            rows = inputs.numel()//d
            kernels()[1][(rows,)](g,x,weight,stat,rstd,output,skip,skip_incoming is not None,
                *ss,h,t,d,*xs[:3],*gs,True,1<<(d-1).bit_length(),num_warps=4,enable_fp_fusion=False)
            return output,None,incoming if ctx.post else None,None

    def operation(inputs,weight,*,residual=None):
        if (inputs.ndim not in (2,3) or inputs.shape[-1]!=1536 or not inputs.is_contiguous()
                or inputs.dtype!=torch.bfloat16 or not inputs.is_cuda
                or not 0<inputs.numel()//1536<=32768
                or weight.dtype!=torch.bfloat16 or weight.requires_grad
                or weight.device!=inputs.device or tuple(weight.shape)!=(1536,)
                or not weight.is_contiguous()
                or residual is not None and (residual.dtype!=inputs.dtype or residual.device!=inputs.device
                    or residual.shape!=inputs.shape or not residual.is_contiguous())):
            raise ValueError('Frozen contiguous BF16 full-row D1536 component required')
        return ResidualRMS.apply(inputs,weight,residual,residual is not None)
    return operation
