"""Opt-in frozen BF16 RMS fusion; FP32 statistics and native rounding boundaries."""
from contextlib import contextmanager
from functools import lru_cache

KERNELS = '''@triton.jit
def forward(X,W,Y,S,R,H:tl.constexpr,T:tl.constexpr,D:tl.constexpr,
            XB:tl.constexpr,XH:tl.constexpr,XT:tl.constexpr,
            SCALE:tl.constexpr,EPS:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0)
    col=tl.arange(0,BLOCK)
    offset=(row//(H*T))*XB+((row//T)%H)*XH+(row%T)*XT
    x=tl.load(X+offset+col,col<D,other=0).to(tl.float32)
    s=tl.sum(x*x,0)/D+EPS
    r=tl.rsqrt(s)
    y=x*r
    if SCALE:
        w=tl.load(W+col,col<D,other=0).to(tl.float32)
        y=y*w
    tl.store(Y+row*D+col,y.to(tl.bfloat16,fp_downcast_rounding="rtne"),col<D)
    tl.store(S+row,s)
    tl.store(R+row,r)

@triton.jit
def backward(G,X,W,S,R,DX,H:tl.constexpr,T:tl.constexpr,D:tl.constexpr,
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
        g=g*w
    r=tl.load(R+row)
    s=tl.load(S+row)
    # Preserve the native pow(-.5) autograd chain's FP32 operations.
    ds=(tl.sum(g*x,0)*(-0.5))*libdevice.pow(s,-1.5)
    indirect=((ds/D)*2.0)*x
    dx=g*r+indirect
    tl.store(DX+row*D+col,dx.to(tl.bfloat16,fp_downcast_rounding="rtne"),col<D)
'''


@lru_cache(maxsize=1)
def kernels():
    import linecache
    from types import ModuleType
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
    name = str(__file__) + ':kernels'
    linecache.cache[name] = (len(KERNELS), None, KERNELS.splitlines(True), name)
    module = ModuleType('small_sft20_rms_kernels')
    module.__file__ = name
    module.__dict__.update(triton=triton, tl=tl, libdevice=libdevice)
    exec(compile(KERNELS, name, 'exec'), module.__dict__)
    return module.forward, module.backward


def geometry(tensor):
    while tensor.ndim < 4:
        tensor = tensor.unsqueeze(0)
    return tensor, tensor.shape[1], tensor.shape[2], tensor.shape[3], tensor.stride()


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit frozen RMS fusion required')

    class RMS(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inputs, weight, eps):
            x, heads, tokens, dim, stride = geometry(inputs)
            rows = inputs.numel() // dim
            output = torch.empty_like(inputs, memory_format=torch.contiguous_format)
            stats = [torch.empty(rows, device=inputs.device, dtype=torch.float32) for _ in range(2)]
            kernels()[0][(rows,)](x, weight if weight is not None else x, output, *stats,
                heads, tokens, dim, *stride[:3], weight is not None, eps,
                1 << (dim - 1).bit_length(), num_warps=4, enable_fp_fusion=False)
            ctx.save_for_backward(inputs, weight, *stats)
            return output

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, incoming):
            inputs, weight, stat, rstd = ctx.saved_tensors
            x, heads, tokens, dim, xs = geometry(inputs)
            gradient, _, _, _, gs = geometry(incoming)
            output = torch.empty_like(inputs, memory_format=torch.contiguous_format)
            rows = inputs.numel() // dim
            kernels()[1][(rows,)](gradient, x, weight if weight is not None else x, stat, rstd,
                output, heads, tokens, dim, *xs[:3], *gs, weight is not None,
                1 << (dim - 1).bit_length(), num_warps=4, enable_fp_fusion=False)
            return output, None, None

    def norm(inputs, weight, eps):
        if (inputs.ndim not in (2, 3, 4) or inputs.shape[-1] not in (256, 512, 1536)
                or inputs.dtype != torch.bfloat16 or not inputs.is_cuda or inputs.stride(-1) != 1
                or not 0 < inputs.numel() // inputs.shape[-1] <= 2**22 or eps != 1e-6
                or weight is not None and (weight.requires_grad or weight.dtype != torch.bfloat16
                    or weight.device != inputs.device or tuple(weight.shape) != (inputs.shape[-1],))):
            raise ValueError('Fixed resident BF16 frozen D256/512/1536 RMS contract required')
        return RMS.apply(inputs, weight, eps)
    return norm


@contextmanager
def binding(torch, gemma, *, enabled=False):
    operation = create(torch, enabled=enabled)
    original = gemma.Gemma4RMSNorm.forward
    def forward(module, inputs):
        return operation(inputs, module.weight if module.with_scale else None, module.eps)
    gemma.Gemma4RMSNorm.forward = forward
    try:
        yield
    finally:
        if gemma.Gemma4RMSNorm.forward is not forward:
            raise RuntimeError('Frozen RMS binding ownership changed')
        gemma.Gemma4RMSNorm.forward = original
