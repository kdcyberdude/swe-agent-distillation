"""Opt-in fused frozen norm VJP with unchanged native chunked forward.

The weighted backward retains the BF16 incoming-times-weight boundary of the
original preweight_round graph. FP32 row reductions change order and require
same-input numerical qualification. No CUDA access occurs at import.
"""
from functools import lru_cache
import importlib.util
import inspect
from pathlib import Path

KERNEL_SOURCE = '''@triton.jit
def _backward(X,G,W,DX,H:tl.constexpr,T:tl.constexpr,D:tl.constexpr,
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
    s=tl.sum(x*x,0)/D+1.0e-6
    r=tl.rsqrt(s)
    dr=tl.sum(g*x,0)
    # PyTorch rsqrt backward: -0.5 * grad * result.pow(3).
    ds=(-0.5*dr)*((r*r)*r)
    indirect=(ds/D)*(2.0*x)
    dx=g*r+indirect
    tl.store(DX+row*D+col,dx.to(tl.bfloat16,fp_downcast_rounding="rtne"),col<D)
'''


@lru_cache(maxsize=1)
def kernel():
    import linecache
    from types import ModuleType
    import triton
    import triton.language as tl
    if triton.__version__ != '3.7.1':
        raise ValueError('Pinned Triton 3.7.1 required')
    name = str(Path(__file__).resolve()) + ':frozen_norm_vjp'
    linecache.cache[name] = (len(KERNEL_SOURCE), None, KERNEL_SOURCE.splitlines(True), name)
    module = ModuleType('large_sft_frozen_norm_vjp')
    module.__file__ = name
    module.__dict__.update(triton=triton, tl=tl)
    exec(compile(KERNEL_SOURCE, name, 'exec'), module.__dict__)
    return module._backward


def geometry(tensor):
    while tensor.ndim < 4:
        tensor = tensor.unsqueeze(0)
    return tensor, tensor.shape[1], tensor.shape[2], tensor.shape[3], tensor.stride()


def vjp(torch, inputs, weight, incoming):
    if (inputs.ndim not in (3, 4) or inputs.shape[0] != 1 or inputs.shape[-1] not in (256, 512, 5376)
            or not inputs.is_cuda or inputs.dtype != torch.bfloat16 or inputs.stride(-1) != 1
            or incoming.shape != inputs.shape or incoming.dtype != inputs.dtype
            or incoming.device != inputs.device
            or weight is not None and (weight.requires_grad or weight.dtype != inputs.dtype
                or weight.device != inputs.device or tuple(weight.shape) != (inputs.shape[-1],))):
        raise ValueError('Original frozen BF16 large-SFT norm geometry required')
    x, heads, tokens, dim, xs = geometry(inputs)
    gradient, _, _, _, gs = geometry(incoming)
    output = torch.empty_like(inputs, memory_format=torch.contiguous_format)
    rows = inputs.numel() // dim
    kernel()[(rows,)](x, gradient, weight if weight is not None else x, output,
        heads, tokens, dim, *xs[:3], *gs, weight is not None,
        1 << (dim - 1).bit_length(), num_warps=8 if dim == 5376 else 4,
        enable_fp_fusion=False, enable_reflect_ftz=False)
    return output


def create(torch, original, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit fused large-SFT norm VJP admission required')
    path = Path(__file__).parent / 'research/grpo-fullcycle-root-default-20261011-norm-retirement-v1.py'
    spec = importlib.util.spec_from_file_location('large_sft_original_norm_storage', path)
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    forward = previous.create(torch, original, enabled=True)
    function = inspect.getclosurevars(forward).nonlocals['RetiredChunks']

    def backward(ctx, incoming):
        if torch.is_grad_enabled() or ctx.needs_input_grad[1]:
            raise ValueError('First-order input VJP with frozen scale only')
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        saved = ctx.saved_tensors
        inputs, weight = saved[0], saved[1] if ctx.has_weight else None
        original.clear_native_marlin_gpu_cache()
        return vjp(torch, inputs, weight, incoming), None, None, None

    function.backward = staticmethod(backward)
    return forward


def binding(policy, torch, original, *, enabled=False):
    path = Path(__file__).parent / 'research/grpo-fullcycle-root-default-20261011-norm-retirement-v1.py'
    spec = importlib.util.spec_from_file_location('large_sft_norm_binding', path)
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    previous.create = create
    return previous.binding(policy, torch, original, enabled=enabled)
