"""Opt-in native global primal with causal-prefix GEMM backward for E2B32K.

Each repeated head accumulates K/V gradients in FP32, then casts once to BF16
before the original HF repeat-KV reduction. No framework import or GPU access
occurs at import. The selected 1024-query schedule preserves the native primal.
"""
from functools import lru_cache

KERNELS = '''@triton.jit
def delta(O,G,DELTA,N:tl.constexpr,OS:tl.constexpr,OH:tl.constexpr,
          GS:tl.constexpr,GH:tl.constexpr,B:tl.constexpr):
    h=tl.program_id(1)
    rows=tl.program_id(0)*B+tl.arange(0,B)
    d=tl.arange(0,512)
    o=tl.load(O+rows[:,None]*OS+h*OH+d[None,:],rows[:,None]<N,other=0).to(tl.float32)
    g=tl.load(G+rows[:,None]*GS+h*GH+d[None,:],rows[:,None]<N,other=0).to(tl.float32)
    tl.store(DELTA+h*N+rows,tl.sum(o*g,1),rows<N)

@triton.jit
def pack(SCORE,DP,LSE,DELTA,P,DS,N:tl.constexpr,M:tl.constexpr,K:tl.constexpr,
         START:tl.constexpr,LS:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    live=i<8*M*K
    col=i%K
    row=(i//K)%M
    head=i//(M*K)
    score=tl.load(SCORE+i,live,other=0)
    dp=tl.load(DP+i,live,other=0)
    lse=tl.load(LSE+head*LS+START+row,live,other=0)
    delta=tl.load(DELTA+head*N+START+row,live,other=0)
    p=tl.exp(score-lse)
    p=tl.where(col<=START+row,p,0.)
    ds=p*(dp-delta)
    tl.store(P+i,p.to(tl.bfloat16),live)
    tl.store(DS+i,ds.to(tl.bfloat16),live)
'''


@lru_cache(maxsize=1)
def kernels():
    import linecache
    from types import ModuleType
    import triton
    import triton.language as tl
    name = str(__file__) + ':kernels'
    linecache.cache[name] = (len(KERNELS), None, KERNELS.splitlines(True), name)
    module = ModuleType('small_sft_global_bmm_kernels')
    module.__file__ = name
    module.__dict__.update(triton=triton, tl=tl)
    exec(compile(KERNELS, name, 'exec'), module.__dict__)
    return module.delta, module.pack


def _vjp(torch, incoming, query, key, value, output, lse):
    if incoming.stride(-1) != 1:
        incoming = incoming.contiguous()
    length = query.shape[1]
    row_delta = torch.empty((8, length), device=query.device, dtype=torch.float32)
    primitive = kernels()
    primitive[0][((length + 15) // 16, 8)](
        output, incoming, row_delta, length, *output.stride()[1:3], *incoming.stride()[1:3],
        16, num_warps=4, enable_fp_fusion=False)
    q, k, v, g = [t.transpose(1, 2).squeeze(0) for t in (query, key, value, incoming)]
    dq = torch.empty_like(q, memory_format=torch.contiguous_format)
    dk = torch.zeros_like(k, dtype=torch.float32, memory_format=torch.contiguous_format)
    dv = torch.zeros_like(dk)
    for start in range(0, length, 1024):
        end = min(start + 1024, length)
        qs, gs = q[:, start:end], g[:, start:end]
        ks, vs = k[:, :end], v[:, :end]
        score = torch.bmm(qs, ks.transpose(1, 2), out_dtype=torch.float32)
        dp = torch.bmm(gs, vs.transpose(1, 2), out_dtype=torch.float32)
        probability = torch.empty_like(score, dtype=torch.bfloat16)
        ds = torch.empty_like(probability)
        count = score.numel()
        primitive[1][((count + 255) // 256,)](
            score, dp, lse, row_delta, probability, ds, length,
            end - start, end, start, lse.stride(1), 256,
            num_warps=4, enable_fp_fusion=False)
        del score, dp
        dq[:, start:end].copy_(torch.bmm(ds, ks))
        dk[:, :end].add_(torch.bmm(ds.transpose(1, 2), qs, out_dtype=torch.float32))
        dv[:, :end].add_(torch.bmm(probability.transpose(1, 2), gs, out_dtype=torch.float32))
        del probability, ds
    gradients = [dq, dk.to(torch.bfloat16), dv.to(torch.bfloat16)]
    return tuple(g.unsqueeze(0).transpose(1, 2) for g in gradients)


@lru_cache(maxsize=1)
def _backward_operator(torch):
    def backward(incoming, query, key, value, output, lse):
        return _vjp(torch, incoming, query, key, value, output, lse)
    return torch.library.custom_op(
        'small_sft::global_bmm_backward', backward, mutates_args=(),
        schema='(Tensor incoming, Tensor query, Tensor key, Tensor value, Tensor output, Tensor lse) -> (Tensor, Tensor, Tensor)')


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit native-primal global BMM backward admission required')
    backward = _backward_operator(torch)

    class Global(torch.autograd.Function):
        @staticmethod
        def forward(ctx, query, key, value):
            output, lse, *_ = torch.ops.aten._efficient_attention_forward(
                query, key, value, None, None, None, None, None, 0., 1, True, scale=1.)
            ctx.save_for_backward(query, key, value, output, lse)
            return output

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, incoming):
            query, key, value, output, lse = ctx.saved_tensors
            gradients = backward(incoming, query, key, value, output, lse)
            return tuple(g if needed else None for g, needed in zip(gradients, ctx.needs_input_grad))

    def attention(query, key, value):
        if (tuple(query.shape[:2]) != (1, 8) or tuple(key.shape[:2]) != (1, 1)
                or query.shape[2:] != key.shape[2:] or key.shape != value.shape
                or query.shape[-1] != 512 or not 0 < query.shape[2] <= 32768
                or any(t.dtype != torch.bfloat16 or not t.is_cuda or t.device != query.device
                       or t.stride(-1) != 1 for t in (query, key, value))):
            raise ValueError('Fixed E2B BF16 global8:1 D512 contract required')
        def repeat(tensor):
            batch, heads, tokens, dimension = tensor.shape
            return tensor[:, :, None, :, :].expand(batch, heads, 8, tokens, dimension).reshape(
                batch, heads * 8, tokens, dimension)
        return Global.apply(query.transpose(1, 2), repeat(key).transpose(1, 2), repeat(value).transpose(1, 2))
    return attention
