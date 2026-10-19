"""Prefix scheduling, causal softmax, grouped heads, and ragged output placement."""
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import small_sft_prefix_forward as candidate


@pytest.mark.parametrize('length,chunk,heads', [(17, 256, 1), (259, 256, 4), (513, 512, 8)])
def test_prefix_matches_causal_bf16_probability_reference(monkeypatch, length, chunk, heads):
    generator = torch.Generator().manual_seed(31)
    q = torch.randn((1, length, 8, 512), generator=generator, dtype=torch.bfloat16) * .1
    # Exercise expanded shared-KV storage with a zero head stride.
    k, v = [torch.randn((1, length, 1, 512), generator=generator,
                        dtype=torch.bfloat16).expand_as(q) for _ in range(2)]
    calls = []

    def probabilities(_torch, score, lse, *, length, start, head):
        end = score.shape[-1]
        rows = score.shape[1]
        mask = torch.arange(end)[None, :] > start + torch.arange(rows)[:, None]
        score = score.double().masked_fill(mask, -float('inf'))
        lse[0, head:head + score.shape[0], start:start + rows] = score.logsumexp(-1)
        calls.append((start, end, head, score.shape[0]))
        return score.softmax(-1).bfloat16()

    def bmm(left, right, *, out_dtype=None):
        return torch.bmm(left.double(), right.double()).to(out_dtype or left.dtype)

    monkeypatch.setattr(candidate, 'probabilities', probabilities)
    proxy = SimpleNamespace(**{name: getattr(torch, name) for name in
        ('bfloat16', 'float32', 'empty', 'empty_like', 'contiguous_format')}, bmm=bmm)
    output, lse = candidate.forward(proxy, q, k, v, query_chunk=chunk, heads=heads)
    # CPU substitutes isolate scheduling from BLAS/softmax reduction choices.
    # Actual CUDA arithmetic has separate represented-input reference gates.
    score = torch.matmul(q.transpose(1, 2).double(), k.transpose(1, 2).transpose(2, 3).double()).float().double()
    score.masked_fill_(torch.ones(length, length, dtype=torch.bool).triu(1), -float('inf'))
    expected = torch.matmul(score.softmax(-1).bfloat16().double(), v.transpose(1, 2).double()).bfloat16()
    torch.testing.assert_close(output, expected.transpose(1, 2), rtol=0, atol=0)
    torch.testing.assert_close(lse, score.logsumexp(-1).float(), rtol=0, atol=0)
    assert sum((end - start) * batch for start, end, _, batch in calls) == length * 8
    assert all(end == min(start + chunk, length) for start, end, _, _ in calls)


def test_rejects_unbounded_schedule():
    with pytest.raises(ValueError, match='bounded'):
        candidate.forward(torch, None, None, None, query_chunk=32768)


def test_rejects_wrong_dimension():
    x = torch.zeros((1, 17, 8, 256), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match='contract'):
        candidate.forward(torch, x, x, x)
