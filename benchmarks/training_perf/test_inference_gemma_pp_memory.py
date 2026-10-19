from types import SimpleNamespace
import weakref

import pytest
import torch
from torch import nn
from vllm.model_executor.models.utils import PPMissingLayer

from benchmarks.training_perf.inference_gemma_pp_memory import GemmaPipelineMemoryWorker, Worker, release_intermediate_embedding


def model():
    embedding = nn.Embedding(16, 8, dtype=torch.bfloat16)
    head = nn.Linear(8, 16, bias=False, dtype=torch.bfloat16)
    head.weight = embedding.weight
    decoder = nn.Module()
    decoder.embed_tokens = embedding
    inner = nn.Module()
    inner.embed_tokens, inner.self_decoder = embedding, decoder
    inner.embed_tokens_per_layer, inner.fast_prefill_enabled = None, False
    inner.executed_linear = nn.Linear(8, 8, dtype=torch.bfloat16)
    outer = nn.Module()
    outer.model, outer.lm_head = inner, head
    return outer


def test_unused_aliases_are_removed_but_executed_parameters_stay_identical():
    for rank in (0, 5):
        m = model()
        original = dict(m.named_parameters())
        assert release_intermediate_embedding(m, rank, 6) == 0
        assert dict(m.named_parameters()) == original
    m = model()
    weight = m.model.executed_linear.weight
    before = weight.clone()
    assert release_intermediate_embedding(m, 2, 6) == 16 * 8 * 2
    assert isinstance(m.model.embed_tokens, PPMissingLayer)
    assert isinstance(m.model.self_decoder.embed_tokens, PPMissingLayer)
    assert isinstance(m.lm_head, PPMissingLayer)
    assert m.model.executed_linear.weight is weight and torch.equal(weight, before)
    with pytest.raises(ValueError, match="six-stage"):
        release_intermediate_embedding(model(), 1, 3)


def test_untied_or_per_layer_embeddings_refuse_memory_change():
    m = model()
    m.model.embed_tokens_per_layer = nn.Embedding(2, 2)
    original = m.model.embed_tokens
    with pytest.raises(ValueError, match="Expected tied"):
        release_intermediate_embedding(m, 1, 6)
    assert m.model.embed_tokens is original
    m = model()
    m.lm_head.weight = nn.Parameter(m.lm_head.weight.clone())
    with pytest.raises(ValueError, match="Expected tied"):
        release_intermediate_embedding(m, 1, 6)


def test_native_temporary_untie_config_flag_does_not_replace_loaded_alias_check(monkeypatch):
    worker = object.__new__(GemmaPipelineMemoryWorker)
    worker.model_config = SimpleNamespace(hf_text_config=SimpleNamespace(
        hidden_size=5376, num_hidden_layers=60, hidden_size_per_layer_input=0, tie_word_embeddings=False))
    worker.parallel_config = SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=6)
    worker.lora_config = None
    worker.cache_config = SimpleNamespace(kv_sharing_fast_prefill=False)
    def stop_after_guard(*args, **kwargs):
        raise RuntimeError("Native load reached")
    monkeypatch.setattr(Worker, "load_model", stop_after_guard)
    with pytest.raises(RuntimeError, match="Native load reached"):
        worker.load_model()


def test_native_bound_weight_loader_cycle_does_not_retain_unused_storage():
    m = model()
    embedding = m.model.embed_tokens
    embedding.weight.weight_loader = embedding.forward
    reference = weakref.ref(embedding.weight)
    del embedding
    assert release_intermediate_embedding(m, 3, 6) == 256
    assert reference() is None
