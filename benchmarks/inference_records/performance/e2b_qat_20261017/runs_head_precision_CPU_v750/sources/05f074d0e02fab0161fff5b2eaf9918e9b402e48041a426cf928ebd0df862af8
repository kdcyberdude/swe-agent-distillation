"""Actual-input output-head error metrics and exception-safe native routing."""
from contextlib import contextmanager
import hashlib


@contextmanager
def head_dtype(processor, value):
    original = processor.head_dtype
    processor.head_dtype = value
    try:
        yield
    finally:
        processor.head_dtype = original


def fingerprint(tensor):
    import torch
    value = tensor.detach().to(device='cpu').contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(value)).hexdigest()


def score(reference, actual):
    import torch
    assert reference.device.type == actual.device.type == 'cpu'
    assert reference.dtype == torch.float64 and reference.shape == actual.shape
    assert torch.isfinite(reference).all() and torch.isfinite(actual).all()
    delta = (reference - actual.double()).abs()
    maximum = float(delta.max())
    rms = float(delta.square().mean().sqrt())
    largest = delta.flatten().topk(min(16, delta.numel()))
    result = dict(max_absolute_error=maximum, RMS_error=rms,
        normalized_max_error=maximum / max(1., float(reference.abs().max())),
        normalized_RMS_error=rms / max(1., float(reference.square().mean().sqrt())),
        largest_errors=[dict(row=int(index) // reference.shape[-1], column=int(index) % reference.shape[-1],
            absolute_error=float(error), reference=float(reference.flatten()[index]),
            actual=float(actual.flatten()[index])) for error, index in zip(largest.values, largest.indices, strict=True)])
    result['FP32_tolerance_passed'] = (result['normalized_max_error'] <= 2**-16
                                      and result['normalized_RMS_error'] <= 2**-18)
    return result


def no_worse(candidate, before, after):
    return all(candidate[key] <= min(before[key], after[key]) for key in ('max_absolute_error', 'RMS_error'))
