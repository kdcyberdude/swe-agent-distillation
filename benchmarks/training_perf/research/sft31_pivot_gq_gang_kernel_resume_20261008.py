"""Sampled ideal-softmax gQ arithmetic screen; no training backend registration."""
import torch


def selected_gradients(query, key, value, incoming, positions):
    assert query.dtype == incoming.dtype == torch.bfloat16
    assert key.dtype == value.dtype == torch.float32 and key.shape == value.shape
    assert query.shape[:2] == (1, 4) and key.shape[:2] == (1, 1)
    assert positions == [0, 511, 1023] and query.shape[2] == key.shape[2] == 1024
    q = query[:, :, positions].float()
    g = incoming[:, :, positions].float()
    k, v = key[:, 0], value[:, 0]
    score = q @ k.transpose(-1, -2)
    allowed = torch.arange(1024, device=q.device)[None, :] <= torch.tensor(positions, device=q.device)[:, None]
    assert bool(torch.isfinite(score).all())
    probability = score.masked_fill(~allowed, -torch.inf).softmax(-1)
    pivot = probability.argmax(-1)
    dp = g @ v.transpose(-1, -2)
    uncentered_ds = probability * (dp - (probability * dp).sum(-1, keepdim=True))
    # Subtract values before multiplying by incoming g; no rounded-dot subtraction.
    centered_values = v[0][None, None, None] - v[0][pivot][:, :, :, None]
    centered_dp = torch.einsum('bhrd,bhrkd->bhrk', g, centered_values)
    centered_ds = probability * (centered_dp - (probability * centered_dp).sum(-1, keepdim=True))
    control = uncentered_ds @ k
    candidate = centered_ds @ k
    return {'explicit_uncentered_gQ': control.to(query.dtype),
        'preproduct_centered_gQ': candidate.to(query.dtype),
        'explicit_uncentered_gQ_F32': control, 'preproduct_centered_gQ_F32': candidate,
        'common_probability_F32': probability, 'pivot': pivot,
        'uncentered_dS_F32': uncentered_ds, 'centered_dS_F32': centered_ds,
        'centered_dP_F32': centered_dp, 'uncentered_dP_F32': dp}
