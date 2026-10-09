"""Experimental paired native BF16 multiply partials; no installation.

For Z=A*U, return gA=gZ*U and gU=gZ*A with FP32 products and BF16
outputs. Callers must admit retained inputs and lease the executing GPU.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _backward(GZ, A, U, GA, GU, N: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < N
    incoming = tl.load(GZ + index, valid, 0).to(tl.float32)
    activation = tl.load(A + index, valid, 0).to(tl.float32)
    up = tl.load(U + index, valid, 0).to(tl.float32)
    tl.store(GA + index, incoming * up, valid)
    tl.store(GU + index, incoming * activation, valid)


def backward(incoming, activation, up):
    if any(value.dtype != torch.bfloat16 or not value.is_cuda
           or not value.is_contiguous() or value.device != activation.device
           or value.shape != activation.shape for value in (incoming, activation, up)):
        raise ValueError('Paired partials require matching contiguous CUDA BF16 operands')
    grad_activation = torch.empty_like(activation)
    grad_up = torch.empty_like(up)
    _backward[(triton.cdiv(activation.numel(), 1024),)](
        incoming, activation, up, grad_activation, grad_up, activation.numel(), 1024,
        num_warps=4, enable_fp_fusion=False)
    return grad_activation, grad_up
