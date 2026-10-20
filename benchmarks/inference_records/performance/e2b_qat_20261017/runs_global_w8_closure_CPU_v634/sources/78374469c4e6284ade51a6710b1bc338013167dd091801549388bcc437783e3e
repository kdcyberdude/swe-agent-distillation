"""Exact represented-weight reference for the original group32 E2B QAT format."""
import torch


def unpack_w4a16(packed, scales):
    """Original checkpoint layout: packed[N,K/8], BF16 scales[N,K/32]."""
    if (packed.dtype != torch.int32 or scales.dtype != torch.bfloat16
            or packed.ndim != 2 or scales.ndim != 2
            or packed.shape[0] != scales.shape[0] or packed.shape[1] != scales.shape[1] * 4):
        raise ValueError('Require original signed-int32 storage and BF16 group32 scales')
    shifts = torch.arange(8, device=packed.device) * 4
    integers = ((packed.to(torch.int64)[..., None] >> shifts) & 15).reshape(packed.shape[0], -1) - 8
    return integers.to(torch.float64) * scales.to(torch.float64).repeat_interleave(32, dim=1)


def error_metrics(reference, actual):
    if reference.shape != actual.shape or reference.dtype != torch.float64:
        raise ValueError('Require matching shapes and an FP64 reference')
    actual = actual.to(torch.float64)
    if not torch.isfinite(reference).all() or not torch.isfinite(actual).all():
        raise ValueError('Nonfinite operation output')
    difference = (actual - reference).abs()
    scale = max(reference.square().mean().sqrt().item(), 1e-8)
    # torch.quantile rejects tensors above2**24 elements; the original wide
    # MLP matrices exceed that limit. Sort once for the same linear quantiles.
    values = difference.flatten().sort().values
    percentiles = (50, 90, 99, 99.9, 100)
    positions = torch.tensor(percentiles, device=values.device, dtype=torch.float64) / 100 * (values.numel() - 1)
    lower, upper = positions.floor().long(), positions.ceil().long()
    quantiles = values[lower] + (values[upper] - values[lower]) * (positions - lower)
    return dict(reference_RMS=scale,
        normalized_RMS_error=difference.square().mean().sqrt().item() / scale,
        max_absolute_error_over_reference_RMS=difference.max().item() / scale,
        absolute_error_percentiles={str(p): value for p, value in zip(percentiles, quantiles.tolist(), strict=True)})
