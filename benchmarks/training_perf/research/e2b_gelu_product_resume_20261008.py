"""Forward-only retained narrow BF16 GELU(tanh) plus product prototype.

The activation is rounded to BF16 before the product, and both outputs remain
visible. Native CUDA/compiler equality must be checked by the operation probe.
No autograd or model integration is supplied.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

SHAPE = (1, 7892, 6144)


@triton.jit
def _forward(G, U, A, Z, N: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < N
    x = tl.load(G + index, valid, 0).to(tl.float32)
    up = tl.load(U + index, valid, 0).to(tl.float32)
    cube = (x * x) * x
    inner = 0.7978845834732056 * (x + 0.044714998453855515 * cube)
    activation32 = (0.5 * x) * (1.0 + libdevice.tanh(inner))
    activation16 = activation32.to(tl.bfloat16)
    product32 = activation16.to(tl.float32) * up
    tl.store(A + index, activation16, valid)
    tl.store(Z + index, product32, valid)


def forward(gate, up):
    if any(value.dtype != torch.bfloat16 or not value.is_cuda
           or not value.is_contiguous() or value.device != gate.device
           or tuple(value.shape) != SHAPE or value.requires_grad for value in (gate, up)):
        raise ValueError('Retained forward probe requires matching contiguous CUDA BF16 no-grad narrow operands')
    activation, product = torch.empty_like(gate), torch.empty_like(gate)
    _forward[(triton.cdiv(gate.numel(), 1024),)](
        gate, up, activation, product, gate.numel(), 1024,
        num_warps=4, enable_fp_fusion=True)
    return activation, product
