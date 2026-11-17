"""Experimental first-order FP32 LoRA linear; no device or layer installation.

Only the three linear GEMMs request high precision. The setting is process-global,
so concurrent precision changes are unsupported. Counters establish the requested
mode, not tensor-core dispatch. No-grad/inference stays native; reentrant training
checkpointing therefore needs separate admission on hardware with TF32.
"""

from contextlib import contextmanager

import torch
from torch.nn import functional as F
from torch.autograd.function import once_differentiable


@contextmanager
def _high_precision(stats, phase):
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision('high')
        if stats is not None:
            key = phase + '_calls'
            stats[key] = stats.get(key, 0) + 1
            stats['last_precision'] = torch.get_float32_matmul_precision()
            stats['last_allow_tf32'] = torch.backends.cuda.matmul.allow_tf32
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


class _TF32Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, stats):
        ctx.save_for_backward(x, weight)
        ctx.stats = stats
        with _high_precision(stats, 'forward'):
            return F.linear(x, weight)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        # Unpacking can replay a nonreentrant checkpoint: keep that replay native.
        x, weight = ctx.saved_tensors
        if torch.is_autocast_enabled(x.device.type):
            raise ValueError('TF32 LoRA linear does not support active autocast')
        rows = dy.reshape(-1, weight.shape[0])
        dx = dw = None
        with _high_precision(ctx.stats, 'backward'):
            if ctx.needs_input_grad[0]:
                dx = torch.matmul(rows, weight).reshape_as(x)
            if ctx.needs_input_grad[1]:
                dw = torch.matmul(rows.mT, x.reshape(-1, x.shape[-1]))
        return dx, dw, None


def apply_tf32_linear(x, weight, optional_stats=None):
    """Bias-free FP32 linear, with native inference and explicit zero gradients.

    Active autocast is unsupported in the candidate path. Leading row dimensions
    and noncontiguous views are preserved; higher derivatives are unsupported.
    """
    if x.dtype != torch.float32 or weight.dtype != torch.float32:
        raise ValueError('TF32 LoRA linear requires float32 input and weight')
    if x.ndim < 1 or weight.ndim != 2:
        raise ValueError('TF32 LoRA linear requires input rows and a 2D weight')
    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        return F.linear(x, weight)
    if torch.is_autocast_enabled(x.device.type):
        raise ValueError('TF32 LoRA linear does not support active autocast')
    return _TF32Linear.apply(x, weight, optional_stats)
