"""Unqualified Triton FlexAttention forward/backward, with native scale/masks.

The compiler supplies the same causal/GQA expression and its VJP. Compilation
and any recomputed forward are included in diagnostic timing. No CUDA on import.
"""
from functools import lru_cache
from types import SimpleNamespace

try:
    from . import large_sft_native_pack_attention as native
except ImportError:
    import large_sft_native_pack_attention as native

LENGTHS = native.LENGTHS
OPTIONS = dict(BACKEND='TRITON', BLOCK_M=32, BLOCK_N=32,
    BLOCK_M1=16, BLOCK_N1=32, BLOCK_M2=32, BLOCK_N2=16,
    num_warps=8, num_stages=1, PRESCALE_QK=False,
    ROWS_GUARANTEED_SAFE=True)


def mask_for(window):
    def allowed(batch, head, query, key):
        causal = query >= key
        return causal if window is None else causal & (query-key < window)
    return allowed


class Engine:
    def __init__(self, torch):
        from torch.nn.attention.flex_attention import flex_attention, create_block_mask
        import torch._inductor.config
        torch._inductor.config.compile_threads = 2
        self.torch = torch
        self.make_mask = create_block_mask
        self.compiled = torch.compile(flex_attention, fullgraph=True, dynamic=False)

    @lru_cache(maxsize=16)
    def block_mask(self, length, window, device):
        return self.make_mask(mask_for(window), 1, 1, length, length,
                              device=device, BLOCK_SIZE=128, _compile=True)

    def output(self, q, k, v, window):
        return self.compiled(q, k, v, block_mask=self.block_mask(q.shape[2],window,str(q.device)),
            scale=1.0, enable_gqa=True, kernel_options=OPTIONS)

    def vjp(self, q, k, v, incoming, window):
        with self.torch.enable_grad():
            inputs = [value.detach().requires_grad_() for value in (q,k,v)]
            output = self.output(*inputs,window)
            return self.torch.autograd.grad(output,inputs,incoming.transpose(1,2).contiguous())


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit FlexAttention experiment admission required')
    core = native.create(torch,enabled=True)
    engine = Engine(torch)
    def forward(q,k,v,window):
        core.validate(q,k,v,window=window)
        return engine.output(q,k,v,window).transpose(1,2).contiguous()
    def vjp(q,k,v,incoming,window):
        core.validate(q,k,v,incoming,window=window)
        return engine.vjp(q,k,v,incoming,window)
    return SimpleNamespace(forward=forward,vjp=vjp,validate=core.validate,flags=core.flags,
        numerical_qualified=False,training_quality_qualified=False,
        candidate_arithmetic='Triton FlexAttention BF16/FP32 causal/local/GQA forward and VJP,scale1',
        kernel_options=OPTIONS)
