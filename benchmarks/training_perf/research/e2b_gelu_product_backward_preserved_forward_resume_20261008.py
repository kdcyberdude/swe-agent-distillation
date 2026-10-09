"""First-order stable VJP with the original native activation and product."""
import torch

from e2b_gelu_product_autograd_resume_20261008 import supported
from e2b_gelu_product_backward_stable_resume_20261008 import backward


class ProductFromActivation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up, activation):
        ctx.save_for_backward(gate, up, activation)
        return activation * up

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, incoming):
        gate_gradient, up_gradient = backward(*ctx.saved_tensors, incoming)
        return gate_gradient, up_gradient, None


def product_from_activation(gate, up, activation):
    if not supported(gate, up):
        return activation * up
    # The fused gate VJP replaces the activation edge. Keeping both edges
    # would traverse the native activation backward a second time.
    return ProductFromActivation.apply(gate, up, activation.detach())
