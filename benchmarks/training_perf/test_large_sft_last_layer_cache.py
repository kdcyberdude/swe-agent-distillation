from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_last_layer_cache_run as candidate


def test_placement_reaches_actual_cache_put_and_preserves_complete_bytes(monkeypatch):
    source = candidate.upstream.pipeline.original
    monkeypatch.setattr(source,'REPORTS',[])
    weights = SimpleNamespace(backend=SimpleNamespace(owner=SimpleNamespace(
        device=SimpleNamespace(index=2),native=SimpleNamespace(_native_forward=None))))
    plan = dict(operation=dict(actual_tokens=[13]*6))
    value = torch.arange(13*5376,dtype=torch.float32).to(torch.bfloat16).reshape(1,13,5376)
    with candidate.placement(),torch.no_grad():
        state = source.Cache(torch,weights,plan)
        state.put(59,value)
        kind,retained = state.entries[59]
        assert kind == 'gpu' and retained.data_ptr() != value.data_ptr()
        restored = state.take(59)
        assert torch.equal(value.view(torch.int16),restored.view(torch.int16))
        assert not state.entries and state.gpu_bytes == 0
        assert state.stats['GPU_layers'] == 1 and 45 not in source.GPU_LAYERS


def test_placement_restores_both_source_and_runtime_metadata_on_exception():
    source = candidate.upstream.pipeline.original
    original,metadata = source.GPU_LAYERS,candidate.upstream.cache.GPU_LAYERS
    with pytest.raises(RuntimeError,match='retained failure'):
        with candidate.placement():
            assert source.GPU_LAYERS == candidate.upstream.cache.GPU_LAYERS == tuple(range(48,60))
            raise RuntimeError('retained failure')
    assert source.GPU_LAYERS is original and candidate.upstream.cache.GPU_LAYERS is metadata
