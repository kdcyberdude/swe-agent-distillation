"""Local prefill mask/operand regressions; CPU only."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import large_gspo_prefill as candidate


@pytest.mark.parametrize('length', [1, 129, 513, 1037, 31488, 32768])
def test_pruned_rectangle_retains_every_visible_key(length):
    for start in range(0, length, 512):
        end = min(start+512, length)
        first, last = candidate.key_span(start, end)
        for row in (start, end-1):
            assert first <= max(0, row-1023) <= row < last
        assert last-first <= 1535


@pytest.mark.parametrize('length', [1, 129, 513, 1037])
def test_fp64_matches_dense_local_attention_at_boundaries(length):
    generator = torch.Generator().manual_seed(length)
    q, k, v = [torch.randn(1, heads, length, 8, dtype=torch.float64,
                          generator=generator) / 2 for heads in (32, 16, 16)]
    rows = torch.arange(length)[:, None]
    keys = torch.arange(length)[None, :]
    allowed = (keys <= rows) & (keys > rows-1024)
    with torch.no_grad():
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1),
            attn_mask=allowed, scale=1.).transpose(1, 2)
        actual = candidate.local_prefill(torch, q, k, v)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


def test_no_learner_or_cached_decode_admission():
    q, k, v = [torch.zeros(1, heads, 13, 8) for heads in (32, 16, 16)]
    with pytest.raises(ValueError, match='Inference-only'):
        candidate.local_prefill(torch, q, k, v)
    with torch.no_grad(), pytest.raises(ValueError, match='Complete unpadded'):
        candidate.local_prefill(torch, q[:, :, :1], k, v)


def test_reference_extraction_executes_the_actual_native_route(monkeypatch):
    # Replace only SDPA dispatch for this CPU check; the retained route's
    # partition, inputs, masks and output placement execute as written.
    from contextlib import nullcontext
    import torch.nn.attention
    monkeypatch.setattr(torch.nn.attention, 'sdpa_kernel', lambda *args: nullcontext())
    native = candidate.native_route(torch, {})
    q, k, v = [torch.randn(1, heads, 13, 8, dtype=torch.float64)
               for heads in (32, 16, 16)]
    mask = torch.ones(13, 13, dtype=torch.bool).tril()[None, None]
    with torch.no_grad():
        expected, weights = native(SimpleNamespace(is_causal=True), q, k, v, mask, scaling=1.)
        actual = candidate.local_prefill(torch, q, k, v)
    assert weights is None
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


def test_screen_rejects_scaled_output_significant_outlier_and_nonfinite():
    from large_gspo_prefill_probe import metric
    plan = dict(relative_l2_limit=.02, max_error_over_reference_rms_limit=.1)
    reference = torch.ones(100, dtype=torch.float64)
    assert metric(torch, reference, reference, plan)['passed']
    assert not metric(torch, reference*1.03, reference, plan)['passed']
    outlier = reference.clone()
    outlier[0] += .11
    assert not metric(torch, outlier, reference, plan)['passed']
    outlier[0] = float('nan')
    assert not metric(torch, outlier, reference, plan)['passed']
