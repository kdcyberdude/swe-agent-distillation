"""Experimental frozen BF16 RMS/RoPE fusion with native rounding boundaries.

Only Q/K norm plus rotary application is fused. The represented norm output,
two rotary products, rotary sum and incoming norm gradient still round to BF16.
Requires same-input CUDA forward/backward qualification before training use.
"""
from contextlib import contextmanager
from functools import lru_cache
import inspect
import textwrap


SOURCE = '''@triton.jit
def forward(X,W,C,S,Y,VAR,RSTD,T:tl.constexpr,H:tl.constexpr,D:tl.constexpr,
            XT:tl.constexpr,XH:tl.constexpr,CT:tl.constexpr,ST:tl.constexpr,
            EPS:tl.constexpr):
    row=tl.program_id(0);token=row//H;head=row%H
    col=tl.arange(0,D);other=(col+D//2)%D
    x=tl.load(X+token*XT+head*XH+col).to(tl.float32)
    var=tl.sum(x*x,0)/D+EPS
    rstd=tl.rsqrt(var)
    w=tl.load(W+col).to(tl.float32)
    n=(x*rstd*w).to(tl.bfloat16).to(tl.float32)
    ox=tl.load(X+token*XT+head*XH+other).to(tl.float32)
    ow=tl.load(W+other).to(tl.float32)
    rotated=(ox*rstd*ow).to(tl.bfloat16).to(tl.float32)
    rotated=tl.where(col<D//2,-rotated,rotated)
    cosine=tl.load(C+token*CT+col).to(tl.float32)
    sine=tl.load(S+token*ST+col).to(tl.float32)
    a=(n*cosine).to(tl.bfloat16).to(tl.float32)
    b=(rotated*sine).to(tl.bfloat16).to(tl.float32)
    tl.store(Y+row*D+col,(a+b).to(tl.bfloat16))
    tl.store(VAR+row,var);tl.store(RSTD+row,rstd)

@triton.jit
def backward(G,X,W,C,S,VAR,RSTD,DX,T:tl.constexpr,H:tl.constexpr,D:tl.constexpr,
             XT:tl.constexpr,XH:tl.constexpr,GT:tl.constexpr,GH:tl.constexpr,
             CT:tl.constexpr,ST:tl.constexpr):
    row=tl.program_id(0);token=row//H;head=row%H
    col=tl.arange(0,D);other=(col+D//2)%D
    g=tl.load(G+token*GT+head*GH+col).to(tl.float32)
    og=tl.load(G+token*GT+head*GH+other).to(tl.float32)
    cosine=tl.load(C+token*CT+col).to(tl.float32)
    sine=tl.load(S+token*ST+other).to(tl.float32)
    direct=(g*cosine).to(tl.bfloat16).to(tl.float32)
    rotated=(og*sine).to(tl.bfloat16).to(tl.float32)
    rotated=tl.where(col<D//2,rotated,-rotated)
    norm_incoming=(direct+rotated).to(tl.bfloat16).to(tl.float32)
    w=tl.load(W+col).to(tl.float32)
    weighted=norm_incoming*w
    x=tl.load(X+token*XT+head*XH+col).to(tl.float32)
    var=tl.load(VAR+row);rstd=tl.load(RSTD+row)
    ds=(tl.sum(weighted*x,0)*(-0.5))*libdevice.pow(var,-1.5)
    result=weighted*rstd+((ds/D)*2.0)*x
    tl.store(DX+row*D+col,result.to(tl.bfloat16))
'''


@lru_cache(maxsize=1)
def kernels():
    import linecache
    from types import ModuleType
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
    name = __file__ + ':kernels'
    linecache.cache[name] = (len(SOURCE), None, SOURCE.splitlines(True), name)
    module = ModuleType('small_sft_norm_rope_kernel')
    module.__dict__.update(triton=triton, tl=tl, libdevice=libdevice)
    exec(compile(SOURCE, name, 'exec'), module.__dict__)
    return module.forward, module.backward


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit frozen norm/rotary fusion required')

    class NormRotary(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, cosine, sine, eps):
            _, tokens, heads, dim = x.shape
            y = torch.empty_like(x, memory_format=torch.contiguous_format)
            stats = [torch.empty(tokens * heads, device=x.device, dtype=torch.float32) for _ in range(2)]
            kernels()[0][(tokens * heads,)](x, weight, cosine, sine, y, *stats,
                tokens, heads, dim, *x.stride()[1:3], cosine.stride(1), sine.stride(1), eps,
                num_warps=4, enable_fp_fusion=False)
            ctx.save_for_backward(x, weight, cosine, sine, *stats)
            return y

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, incoming):
            x, weight, cosine, sine, var, rstd = ctx.saved_tensors
            if incoming.stride(-1) != 1:
                incoming = incoming.contiguous()
            _, tokens, heads, dim = x.shape
            dx = torch.empty_like(x, memory_format=torch.contiguous_format)
            kernels()[1][(tokens * heads,)](incoming, x, weight, cosine, sine, var, rstd, dx,
                tokens, heads, dim, *x.stride()[1:3], *incoming.stride()[1:3],
                cosine.stride(1), sine.stride(1), num_warps=4, enable_fp_fusion=False)
            return dx, None, None, None, None

    def norm_rotary(x, weight, cosine, sine, eps):
        if (x.ndim != 4 or x.shape[0] != 1 or x.shape[2] not in (1, 8)
                or x.shape[3] not in (256, 512) or not 0 < x.shape[1] <= 32768
                or not x.is_cuda or eps != 1e-6 or tuple(weight.shape) != (x.shape[3],)
                or tuple(cosine.shape) != (1, x.shape[1], x.shape[3]) or sine.shape != cosine.shape
                or any(t.dtype != torch.bfloat16 or t.device != x.device or t.stride(-1) != 1
                       for t in (x, weight, cosine, sine))
                or any(t.requires_grad for t in (weight, cosine, sine))):
            raise ValueError('Fixed E2B frozen BF16 BSHD Q/K norm and rotary contract required')
        return NormRotary.apply(x, weight, cosine, sine, eps)
    return norm_rotary


@contextmanager
def binding(torch, gemma, *, enabled=False):
    operation = create(torch, enabled=enabled)
    original = gemma.Gemma4TextAttention.forward
    source = textwrap.dedent(inspect.getsource(original))
    edits = [
        ('query_states = self.q_norm(query_states)\n    query_states = apply_rotary_pos_emb(query_states, cos, sin, unsqueeze_dim=2)',
         'query_states = _norm_rope(query_states, self.q_norm.weight, cos, sin, self.q_norm.eps)'),
        ('key_states = self.k_norm(key_states)\n        key_states = apply_rotary_pos_emb(key_states, cos, sin, unsqueeze_dim=2)',
         'key_states = _norm_rope(key_states, self.k_norm.weight, cos, sin, self.k_norm.eps)'),
    ]
    changed = source
    for before, after in edits:
        if changed.count(before) != 1:
            raise ValueError('Exact original Q/K norm/rotary statements required')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(edits):
        inverse = inverse.replace(after, before, 1)
    if inverse != source:
        raise ValueError('Attention norm/rotary source inverse failed')
    scope = {**original.__globals__, '_norm_rope': operation}
    exec(compile(changed, __file__ + ':attention', 'exec'), scope)
    replacement = scope['forward']
    gemma.Gemma4TextAttention.forward = replacement
    try:
        yield
    finally:
        if gemma.Gemma4TextAttention.forward is not replacement:
            raise RuntimeError('Owned norm/rotary attention binding changed')
        gemma.Gemma4TextAttention.forward = original
