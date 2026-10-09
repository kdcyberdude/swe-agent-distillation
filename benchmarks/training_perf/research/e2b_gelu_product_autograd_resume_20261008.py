"""BF16 GELU/product forward fusion with unchanged native local backward.

Prospective dense E2B MLP shapes only. Numerical and training admission are
external; importing this module does not install anything in a model.
"""
import torch
import triton
from e2b_gelu_product_resume_20261008 import _forward


def supported(gate, up):
    return (gate.shape == up.shape and gate.dtype == up.dtype == torch.bfloat16
        and gate.device == up.device and gate.is_cuda and gate.ndim == 3
        and gate.shape[0] == 1 and 0 < gate.shape[1] <= 8192
        and gate.shape[2] in (6144, 12288))


def forward(gate, up):
    if not supported(gate, up):
        raise ValueError('Prospective E2B dense BF16 MLP shape required')
    gate, up = gate.contiguous(), up.contiguous()
    activation, product = torch.empty_like(gate), torch.empty_like(gate)
    _forward[(triton.cdiv(gate.numel(), 1024),)](
        gate, up, activation, product, gate.numel(), 1024,
        num_warps=4, enable_fp_fusion=True)
    return activation, product


class GELUProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up):
        activation, product = forward(gate, up)
        ctx.save_for_backward(gate, up, activation)
        return product

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, incoming):
        gate, up, activation = ctx.saved_tensors
        activation_gradient = incoming * up
        up_gradient = incoming * activation
        gate_gradient = torch.ops.aten.gelu_backward(activation_gradient, gate, approximate='tanh')
        return gate_gradient, up_gradient


def product(gate, up):
    if not supported(gate, up):
        return torch.nn.functional.gelu(gate, approximate='tanh') * up
    return GELUProduct.apply(gate, up)
