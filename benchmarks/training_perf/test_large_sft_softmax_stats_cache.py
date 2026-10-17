from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_softmax_stats_cache as cache


@pytest.mark.parametrize('owned_heads',[(0,1,2,3),(1,2,3)])
def test_forward_warm_replay_and_reverse_head_consumption(owned_heads):
    cursor = SimpleNamespace(window=('forward',5))
    state = cache.State(torch,cursor,12288,owned_heads,12544)
    tensors = [torch.full((2048,2),head,dtype=torch.float32) for head in range(4)]
    for value in tensors:state.export(value,12032,256)
    cursor.window = 'backward',5
    for value in tensors:state.export(value.clone(),12032,256)
    with state.compute(12288,len(owned_heads)):
        for head in reversed(owned_heads):assert state.take(12032,256) is tensors[head]
    # The peer's document never uses this rank's cached statistics.
    with state.compute(12544,1):
        assert state.take(12288,256) is None
        assert state.take(12032,256) is None
    state.finish()
    assert state.report()['warm_duplicates'] == len(owned_heads)
    assert state.report()['remote_probability_fallbacks'] == 2


def test_changed_saved_statistics_rejected():
    cursor = SimpleNamespace(window=('forward',5))
    state = cache.State(torch,cursor,12288,(1,2,3),None)
    tensors = [torch.zeros(2048,2) for _ in range(4)]
    for value in tensors:state.export(value,12032,256)
    tensors[3].add_(1)
    cursor.window = 'backward',5
    with pytest.raises(AssertionError,match='Cached softmax statistics changed'):
        with state.compute(12288,3):state.take(12032,256)


def test_warm_replay_byte_mismatch_rejected():
    cursor = SimpleNamespace(window=('forward',5))
    state = cache.State(torch,cursor,12288,(0,1,2,3),None)
    for _ in range(4):state.export(torch.zeros(2048,2),12032,256)
    cursor.window = 'backward',5
    with pytest.raises(AssertionError,match='Warm replay softmax statistics differ'):
        state.export(torch.ones(2048,2),12032,256)


def test_unknown_document_and_missing_head_rejected():
    cursor = SimpleNamespace(window=('backward',5))
    state = cache.State(torch,cursor,12288,(1,2,3),12544)
    with pytest.raises(AssertionError):
        with state.compute(12800,1):pass
    with pytest.raises(AssertionError):
        with state.compute(12288,4):pass
