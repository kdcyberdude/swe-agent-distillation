"""Match CUDA RMS's custom autograd boundary in the FP64 CPU composition proof."""
from types import FunctionType

import torch

import test_small_sft_late_rms as proof


def expression(value, weight):
    x = value.double() if value.dtype == torch.float64 else value.float()
    return (x*(x.square().mean(-1, keepdim=True)+1e-6).rsqrt()*weight).to(value.dtype)


class NativeRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight):
        ctx.save_for_backward(inputs, weight)
        return expression(inputs, weight)

    @staticmethod
    def backward(ctx, incoming):
        inputs, weight = ctx.saved_tensors
        with torch.enable_grad():
            local = inputs.detach().requires_grad_()
            gradient, = torch.autograd.grad(expression(local, weight), local, incoming)
        return gradient, None


class Norm(proof.Norm):
    def forward(self, value):
        return NativeRMS.apply(value, self.weight)


def test_native_function_boundary_has_exact_isolated_expression_vjp():
    torch.manual_seed(711)
    inputs = torch.randn(1, 7, 4, dtype=torch.float64)
    weight = torch.randn(4, dtype=torch.float64)
    incoming = torch.randn_like(inputs)
    reference, actual = [inputs.clone().requires_grad_() for _ in range(2)]
    expected_y = expression(reference, weight)
    observed_y = NativeRMS.apply(actual, weight)
    expected, = torch.autograd.grad(expected_y, reference, incoming)
    observed, = torch.autograd.grad(observed_y, actual, incoming)
    assert torch.equal(expected_y, observed_y) and torch.equal(expected, observed)


def test_fp64_composition_is_exact_with_installed_native_function_boundary():
    original = proof.test_full_forward_and_all_input_gradients_exact_with_roots_and_sac
    run = FunctionType(original.__code__, {**original.__globals__, 'Norm': Norm})
    run(torch.float64)
    assert not torch.cuda.is_initialized()
