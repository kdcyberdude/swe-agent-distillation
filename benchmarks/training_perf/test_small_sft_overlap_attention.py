"""CPU semantic checks for overlap, native masks, and stitched LSE geometry."""
import importlib.util
from pathlib import Path

import pytest
import torch

spec = importlib.util.spec_from_file_location('packed_local', Path(__file__).with_name('small_sft_overlap_attention.py'))
candidate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidate)


@pytest.mark.parametrize('length', [1, 255, 256, 257, 511, 512, 513, 1051])
def test_original_mask_and_document_boundaries(monkeypatch, length):
    query = torch.zeros(1, length, 8, 256, dtype=torch.bfloat16)
    key = torch.zeros_like(query)
    tokens = torch.arange(length).to(torch.bfloat16)
    value = tokens[None, :, None, None].expand_as(query)
    positions = torch.arange(length)
    allowed = (positions[None, :] <= positions[:, None]) & (positions[None, :] > positions[:, None] - 512)
    # A nonstandard allowed entry checks that we actually copy the passed mask.
    if length > 256:
        allowed[256, 255] = False
    mask = allowed[None, None]

    def native(q, k, v, bias, *args, **kwargs):
        assert q.shape[0] == (length + 255) // 256
        assert k.shape == v.shape == (q.shape[0], 768, 8, 256)
        assert kwargs == {'scale': 1.}
        legal = bias[:, 0].isfinite()
        weights = legal.double() / legal.sum(-1, keepdim=True)
        out = torch.einsum('bqk,bkhd->bqhd', weights, v.double()).to(q.dtype)
        lse = legal.sum(-1).float().log()[:, None].expand(-1, 8, -1).contiguous()
        return out, lse, torch.tensor(0), torch.tensor(0), 256, 768

    monkeypatch.setattr(torch.ops.aten, '_efficient_attention_forward', native)
    output, lse, _, _ = candidate.packed_forward(torch, query, key, value, mask)
    expected = (allowed.double() @ tokens.double() / allowed.sum(-1)).to(torch.bfloat16)
    torch.testing.assert_close(output[0, :, 0, 0], expected, rtol=0, atol=0)
    torch.testing.assert_close(lse[0, :, :length], allowed.sum(-1).float().log()[None].expand(8, -1))
    assert output.shape == (1, length, 8, 256)
    assert lse.shape == (1, 8, (length + 31) // 32 * 32)
    assert torch.isfinite(output).all() and torch.isfinite(lse).all()


def test_optin_required():
    with pytest.raises(ValueError, match='Explicit overlapping'):
        candidate.create(torch, mask=None)
