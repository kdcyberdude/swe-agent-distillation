"""Unselected BF16 local VJP fusion; original GELU/product forward stays native."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from e2b_gelu_product_autograd_resume_20261008 import supported


@triton.jit
def _backward(G, U, A, DZ, DG, DU, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    x = tl.load(G + i, mask, 0).to(tl.float32)
    u = tl.load(U + i, mask, 0).to(tl.float32)
    a = tl.load(A + i, mask, 0).to(tl.float32)
    dz = tl.load(DZ + i, mask, 0).to(tl.float32)
    # The original multiply's BF16 gradient is the represented GELU input VJP.
    da = (dz * u).to(tl.bfloat16).to(tl.float32)
    beta = 0.7978845834732056
    kappa = 0.044714998453855515
    xx = x * x
    xxx = xx * x
    z = beta * (x + kappa * xxx)
    # 0.5*(1+tanh(z)) = sigmoid(2*z). This avoids subtracting
    # a rounded saturated tanh from one in the negative GELU tail.
    r = libdevice.exp(-2.0 * tl.abs(z))
    denominator = 1.0 + r
    sigmoid = tl.where(z >= 0.0, 1.0 / denominator, r / denominator)
    inner_derivative = beta * (1.0 + (3.0 * kappa) * xx)
    derivative = sigmoid + (2.0 * x) * inner_derivative * (r / (denominator * denominator))
    tl.store(DG + i, da * derivative, mask)
    tl.store(DU + i, dz * a, mask)


def backward(gate, up, activation, incoming):
    if not supported(gate, up) or any(t.shape != gate.shape
            or t.device != gate.device or t.dtype != torch.bfloat16
            for t in (activation, incoming)):
        raise ValueError('Matching dense E2B BF16 local VJP operands required')
    gate, up, activation, incoming = (
        t.contiguous() for t in (gate, up, activation, incoming))
    gate_gradient, up_gradient = torch.empty_like(gate), torch.empty_like(up)
    _backward[(triton.cdiv(gate.numel(), 1024),)](
        gate, up, activation, incoming, gate_gradient, up_gradient,
        gate.numel(), 1024, num_warps=4, enable_fp_fusion=False)
    return gate_gradient, up_gradient


class GELUProductNativeForward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up):
        activation = torch.nn.functional.gelu(gate, approximate='tanh')
        result = activation * up
        ctx.save_for_backward(gate, up, activation)
        return result

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, incoming):
        return backward(*ctx.saved_tensors, incoming)


def product(gate, up):
    if not supported(gate, up):
        return torch.nn.functional.gelu(gate, approximate='tanh') * up
    return GELUProductNativeForward.apply(gate, up)
