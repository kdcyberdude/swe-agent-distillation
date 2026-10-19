import pytest
import torch

from benchmarks.training_perf import large_sft_column_major_vjp_probe as candidate


def test_cached_column_storage_keeps_values_and_rejects_frozen_weight_mutation(monkeypatch):
    monkeypatch.setattr(candidate,'CACHE',{})
    generator = torch.Generator().manual_seed(13)
    incoming = torch.randn((5,8),generator=generator,dtype=torch.bfloat16)
    weight = torch.randn((8,12),generator=generator,dtype=torch.bfloat16)
    assert torch.equal(candidate.matmul(torch,incoming,weight),incoming@weight)
    column = candidate.CACHE[id(weight)][2]
    assert torch.equal(column,weight) and column.shape == weight.shape
    assert column.stride() == (1,8) and weight.stride() == (12,1)
    assert torch.equal(candidate.matmul(torch,incoming,weight),incoming@weight)
    assert candidate.CACHE[id(weight)][2] is column
    weight.add_(1)
    with pytest.raises(AssertionError,match='Frozen MLP weight changed'):
        candidate.matmul(torch,incoming,weight)
