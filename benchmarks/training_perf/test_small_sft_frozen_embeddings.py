"""Frozen PLE lookup values, cache invalidation, alias ownership and restoration."""
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf.small_sft_frozen_embeddings import binding


class Embedding(torch.nn.Embedding):
    def __init__(self, dim):
        super().__init__(19, dim, padding_idx=0, dtype=torch.bfloat16)
        self.register_buffer('embed_scale', torch.tensor(16.))
        self.requires_grad_(False)

    def forward(self, ids):
        return super().forward(ids) * self.embed_scale.to(self.weight.dtype)


def test_lookup_cache_owns_outputs_invalidates_ids_and_restores():
    torch.manual_seed(62)
    ple, tied = Embedding(8960), Embedding(1536)
    ids = torch.tensor([[1, 3, 7, 0, 5]])
    original = Embedding.forward
    parameter = ple.weight
    expected = original(ple, ids)
    tied_expected = original(tied, ids)
    table = ple.weight.detach().clone()
    with binding(torch, SimpleNamespace(Gemma4TextScaledWordEmbedding=Embedding), enabled=True) as state:
        first = ple(ids)
        assert torch.equal(first, expected)
        first.zero_()
        second = ple(ids)
        assert torch.equal(second, expected) and second.data_ptr() != first.data_ptr()
        assert torch.equal(ple(ids.view_as(ids)), expected)
        assert torch.equal(tied(ids), tied_expected)
        ids[0, 1] = 11
        assert torch.equal(ple(ids), original(ple, ids))
        replacement = torch.tensor([[8, 2, 1]])
        assert torch.equal(ple(replacement), original(ple, replacement))
        assert state['cache_hits'] == 2 and state['cache_misses'] == 3
        assert state['cache_bytes'] == 3 * 8960 * 2
        assert state['peak_cache_bytes'] == 5 * 8960 * 2
        assert ple.weight is parameter and torch.equal(ple.weight, table)
    assert Embedding.forward is original and ple.weight is parameter
    assert state['restored'] and state['cache_bytes'] == 0
    assert torch.equal(ple(ids), original(ple, ids))


def test_rejects_stale_weight_and_restores_after_exception():
    ple = Embedding(8960)
    ids = torch.tensor([[1, 2]])
    original = Embedding.forward
    with pytest.raises(RuntimeError, match='table changed'):
        with binding(torch, SimpleNamespace(Gemma4TextScaledWordEmbedding=Embedding), enabled=True):
            ple(ids)
            with torch.no_grad():
                ple.weight.add_(1)
            ple(ids)
    assert Embedding.forward is original and ple.weight.device.type == 'cpu'


def test_explicit_admission_required():
    with pytest.raises(ValueError, match='Explicit'):
        with binding(torch, SimpleNamespace(Gemma4TextScaledWordEmbedding=Embedding)):
            pass
