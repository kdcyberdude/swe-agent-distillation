"""Owning staging, guards, native sparse cache composition and exact restoration."""
import gc
import weakref

import pytest
import torch

import small_sft_host_cache_control as candidate
import small_sft_late_outputs_cache as outputs
import small_sft_projection_cache as projections


def stats():
    return dict(bytes=0, peak_bytes=0, saved=0, reused=0)


def test_owned_host_payload_lifetime_exact_bytes_and_mutation_guards():
    value = torch.randn(1, 7, 4, dtype=torch.bfloat16)
    expected = value.clone()
    weak = weakref.ref(value)
    metadata = stats()
    saved = candidate.Saved(value, metadata)
    del value
    gc.collect()
    assert weak() is None
    assert torch.equal(saved.restore(), expected)
    assert metadata['bytes'] == 0 and metadata['saved'] == metadata['reused'] == 1
    with pytest.raises(AssertionError, match='already consumed'):
        saved.restore()
    value = torch.ones(2)
    saved = candidate.Saved(value, stats())
    value.add_(1)
    with pytest.raises(AssertionError, match='source mutated'):
        saved.restore()
    saved = candidate.Saved(torch.ones(2), stats())
    saved.value.add_(1)
    with pytest.raises(AssertionError, match='payload mutated'):
        saved.restore()


def test_native_early_late_outputs_and_projection_payloads_roundtrip():
    state = dict(outputs={}, bytes=0, replay=False)
    owner = state['outputs']
    early, late = object(), object()
    values = torch.randn(1, 7, 4, dtype=torch.bfloat16)
    example = dict(input_ids=[0]*7, loss_start=4)
    with candidate.binding(torch, state) as staging:
        state['outputs'][early] = values
        assert isinstance(dict.__getitem__(state['outputs'], early), candidate.Saved)
        assert torch.equal(state['outputs'].pop(early), values)
        sparse = outputs.Outputs(torch, {early:0, late:15}, example)
        cache = projections.Cache(torch, {early:0, late:15}, example)
        cache.stats['planned_peak_bytes'] = (7+3)*4*2
        for key in [early, late]:
            sparse[key] = values
            cache.save(key, values)
        for key in [early, late]:
            expected = values.clone()
            if key is late:
                expected[:, :3] = 0
                expected[:, 6:] = 0
            assert torch.equal(sparse.pop(key), expected)
            assert torch.equal(cache.take(key), expected)
        assert sparse.stats['bytes'] == sparse.stats['logical_bytes'] == cache.stats['bytes'] == 0
        assert staging['bytes'] == 0 and staging['saved'] == staging['reused'] == 5
    assert state['outputs'] is owner and staging['restored']
    assert not torch.are_deterministic_algorithms_enabled() and not torch.cuda.is_initialized()


def test_cache_and_dispatch_owners_restore_on_exception():
    state = dict(outputs={}, bytes=0, replay=False)
    owner = state['outputs']
    methods = outputs.Outputs.__setitem__, outputs.Outputs.pop, projections.Cache.save, projections.Cache.take
    with pytest.raises(RuntimeError, match='partial'):
        with candidate.binding(torch, state) as staging:
            assert torch.equal(torch.ones(3)+torch.ones(3), torch.full((3,), 2.))
            raise RuntimeError('partial')
    assert staging['restored'] and state['outputs'] is owner
    assert methods == (outputs.Outputs.__setitem__, outputs.Outputs.pop, projections.Cache.save, projections.Cache.take)
    assert torch.equal(torch.ones(3)+torch.ones(3), torch.full((3,), 2.))


def test_selected_dispatch_uses_strict_flag_and_retires():
    metadata = dict(deterministic_local_backwards=0)
    mode = candidate.LocalDeterministic(torch, metadata)
    mode.operation = torch.ops.aten.add.Tensor
    with mode:
        assert torch.equal(torch.ones(3)+torch.ones(3), torch.full((3,), 2.))
    assert metadata['deterministic_local_backwards'] == 1
    assert not torch.are_deterministic_algorithms_enabled()
