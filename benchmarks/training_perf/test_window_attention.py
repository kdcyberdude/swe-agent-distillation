"""Check tile edges, window edges and the final padded query tile."""
from types import SimpleNamespace

import torch

from window_attention import attention_window


def test_uniform_window_excludes_future_and_expired_tokens():
    tokens = 577  # Last query tile is padded; rows straddle the 512-token window.
    query = torch.zeros(1, 8, tokens, 256, dtype=torch.bfloat16)
    key = torch.zeros(1, 1, tokens, 256, dtype=torch.bfloat16)
    value = torch.zeros_like(key)
    for position in (0, 63, 64, 65, 511, 512, 576):
        value[0, 0, position, 0] = 1
    value.requires_grad_(True)
    positions = torch.arange(tokens)
    allowed = (positions[None, :] <= positions[:, None]) & (positions[None, :] > positions[:, None] - 512)
    mask = torch.zeros(1, 1, tokens, tokens, dtype=torch.bfloat16).masked_fill(~allowed, torch.finfo(torch.bfloat16).min)
    module = SimpleNamespace(is_sliding=True, sliding_window=512)
    actual, probability = attention_window(module, query, key, value, mask, scaling=1.)
    # Follow BF16 probability rounding before the value product, as in eager.
    weights = (allowed.float() / allowed.sum(-1, keepdim=True)).to(torch.bfloat16)
    expected = (weights.float() @ value.detach()[0, 0, :, 0].float()).to(torch.bfloat16)
    assert probability is None
    assert actual.shape == (1, tokens, 8, 256)
    assert torch.equal(actual[0, :, 0, 0], expected)
    actual.sum().backward()
    assert value.grad.isfinite().all() and value.grad.ne(0).any()
