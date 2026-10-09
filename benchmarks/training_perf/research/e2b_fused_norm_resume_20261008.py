"""Experimental BF16-input RMSNorm forward/input VJP; no automatic installation.

Callers must lease a GPU and admit the operation. Weight gradients are excluded:
the current E2B workload freezes norm weights. FP32 arithmetic and final BF16
casts are preserved, but parallel reduction order requires numerical testing.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _forward(X, W, Y, Mean, Rstd, N: tl.constexpr, EPS: tl.constexpr,
             SCALE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    valid = columns < N
    x = tl.load(X + row * N + columns, valid, 0).to(tl.float32)
    mean = tl.sum(x * x, 0) / N + EPS
    rstd = libdevice.rsqrt(mean)
    output = x * rstd
    if SCALE:
        weight = tl.load(W + columns, valid, 0).to(tl.float32)
        output = output * weight
    tl.store(Mean + row, mean)
    tl.store(Rstd + row, rstd)
    tl.store(Y + row * N + columns, output, valid)


@triton.jit
def _backward(X, DY, W, Mean, Rstd, DX, N: tl.constexpr,
              SCALE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    valid = columns < N
    x = tl.load(X + row * N + columns, valid, 0).to(tl.float32)
    gradient = tl.load(DY + row * N + columns, valid, 0).to(tl.float32)
    if SCALE:
        weight = tl.load(W + columns, valid, 0).to(tl.float32)
        gradient = gradient * weight
    mean = tl.load(Mean + row)
    rstd = tl.load(Rstd + row)
    direct = gradient * rstd
    dot = tl.sum(gradient * x, 0)
    # Match pow_backward's factor-before-gradient multiplication order.
    factor = -0.5 * libdevice.pow(mean, -1.5)
    through_mean = (dot * factor) / N
    indirect = through_mean * (2.0 * x)
    tl.store(DX + row * N + columns, direct + indirect, valid)


def geometry(value, weight):
    width = value.shape[-1]
    if (value.dtype != torch.bfloat16 or not value.is_cuda or not value.is_contiguous()
            or width not in (256, 512, 1536)):
        raise ValueError('Only retained contiguous E2B BF16 norm inputs are supported')
    if weight is not None and (weight.dtype != torch.bfloat16 or weight.device != value.device
            or weight.shape != (width,) or not weight.is_contiguous() or weight.requires_grad):
        raise ValueError('Norm weights must have the retained frozen BF16 layout')
    return width, value.numel() // width, weight if weight is not None else value


def forward(value, weight, eps):
    width, rows, pointer = geometry(value, weight)
    if eps != 1e-6:
        raise ValueError('Only the retained E2B epsilon is admitted')
    output = torch.empty_like(value)
    mean = torch.empty(rows, dtype=torch.float32, device=value.device)
    rstd = torch.empty_like(mean)
    _forward[(rows,)](value, pointer, output, mean, rstd, width, eps,
                     weight is not None, triton.next_power_of_2(width),
                     num_warps=4, enable_fp_fusion=False)
    return output, mean, rstd


def backward(value, incoming, weight, mean, rstd):
    width, rows, pointer = geometry(value, weight)
    if (incoming.shape != value.shape or incoming.dtype != value.dtype
            or incoming.device != value.device or not incoming.is_contiguous()
            or mean.shape != (rows,) or rstd.shape != (rows,)
            or mean.dtype != torch.float32 or rstd.dtype != torch.float32
            or mean.device != value.device or rstd.device != value.device
            or not mean.is_contiguous() or not rstd.is_contiguous()):
        raise ValueError('Only the retained incoming gradient and forward statistics are supported')
    output = torch.empty_like(value)
    _backward[(rows,)](value, incoming, pointer, mean, rstd, output, width,
                      weight is not None, triton.next_power_of_2(width),
                      num_warps=4, enable_fp_fusion=False)
    return output
