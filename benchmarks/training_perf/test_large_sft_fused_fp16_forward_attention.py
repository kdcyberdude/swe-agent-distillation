"""CPU dispatch checks for the isolated forward precision change."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_fused_fp16_forward_attention as candidate


@pytest.mark.parametrize('window,dimension,kv_heads', [(1024, 256, 16), (None, 512, 4)])
def test_forward_cast_grouping_output_and_unchanged_vjp(monkeypatch, window, dimension, kv_heads):
    tensors = [torch.arange(heads * 3 * dimension).reshape(1, heads, 3, dimension)
               .remainder(100).to(torch.bfloat16) for heads in (32, kv_heads, kv_heads)]
    q, k, v = tensors
    calls = []
    original_vjp = object()
    core = SimpleNamespace(vjp=original_vjp, flags=lambda: [True, False, False, False, False],
        validate=lambda *_args, **_kwargs: (3, dimension, 32 // kv_heads),
        ledger=dict(local_forward=0, global_forward=0, fused_forward_calls=0))
    monkeypatch.setattr(candidate.backward, 'create', lambda *_args, **_kwargs: core)
    monkeypatch.setattr(candidate, '_empty_fill', lambda *_args: nullcontext())

    def fake(_torch, query, key, value):
        assert all(t.dtype == torch.float16 for t in (query, key, value))
        calls.append(tuple(t.clone() for t in (query, key, value)))
        return query.transpose(1, 2) + value.repeat_interleave(query.shape[1] // value.shape[1], 1).transpose(1, 2)

    monkeypatch.setattr(candidate.fused, '_flash', fake)
    monkeypatch.setattr(candidate.fused, '_efficient', fake)
    result = candidate.create(torch, enabled=True)
    y = result.forward(q, k, v, window)
    expected = (q.half() + v.half().repeat_interleave(32 // kv_heads, 1)).transpose(1, 2).bfloat16()
    assert torch.equal(y, expected)
    assert y.dtype == torch.bfloat16 and tuple(y.shape) == (1, 3, 32, dimension)
    assert result.vjp is original_vjp
    assert len(calls) == (1 if window is not None else 4)
    for group, (query, key, value) in enumerate(calls):
        first, last = (0, 32) if window is not None else (group * 8, (group + 1) * 8)
        assert torch.equal(query, q[:, first:last].half())
        assert torch.equal(key, k.half() if window is not None else k[:, group:group+1].half())
        assert torch.equal(value, v.half() if window is not None else v[:, group:group+1].half())
    assert core.ledger['fused_forward_calls'] == len(calls)


def test_explicit_admission_and_exponent_change_is_not_claimed_exact():
    with pytest.raises(ValueError, match='admission'):
        candidate.create(None)
    tiny = torch.tensor([2.0**-40], dtype=torch.bfloat16)
    assert tiny.item() != 0 and tiny.half().item() == 0
