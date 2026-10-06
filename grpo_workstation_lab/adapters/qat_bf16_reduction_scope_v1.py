"""Keep BF16 matrix reductions in FP32 throughout one update or restoration."""

from contextlib import contextmanager


@contextmanager
def full_precision_bf16_reduction():
    import torch
    prior = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prior
