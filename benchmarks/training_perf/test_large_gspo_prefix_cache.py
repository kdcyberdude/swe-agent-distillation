"""Native global/sliding prefix branches; CPU only, no actor qualification."""
from pathlib import Path
import sys

import pytest
import torch
from transformers.cache_utils import DynamicCache, DynamicLayer, DynamicSlidingWindowLayer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from large_gspo_prefix_cache import copy_prefix, tensor_bytes


def populated():
    cache = DynamicCache()
    cache.layers = [DynamicSlidingWindowLayer(4), DynamicLayer()]
    values = torch.arange(2 * 11 * 8, dtype=torch.bfloat16).reshape(1, 2, 11, 8)
    for index in range(2):
        cache.update(values + index, values + index + 1, index)
    return cache


def assert_same(left, right):
    for a, b in zip(left.layers, right.layers, strict=True):
        assert type(a) is type(b)
        assert a.get_seq_length() == b.get_seq_length()
        assert a.get_mask_sizes(1) == b.get_mask_sizes(1)
        assert torch.equal(a.keys, b.keys)
        assert torch.equal(a.values, b.values)


def test_branched_native_decode_matches_fresh_prefix_after_another_branch_mutates():
    with torch.no_grad():
        original = populated()
        saved = copy_prefix(torch, original, 'cpu')
        expected = populated()
        assert_same(saved, expected)
        # The local prefix retains3 keys but must remember all11 positions.
        assert saved.layers[0].keys.shape[-2] == 3
        assert saved.layers[0].get_seq_length() == 11
        assert tensor_bytes(saved) == (3 + 11) * 2 * 8 * 2 * 2
        original.layers[0]._sliding_window_tensor.fill_(99)
        original.layers[0].keys.zero_()
        original.layers[1].values.zero_()
        for index in range(2):
            original.update(torch.ones(1, 2, 2, 8, dtype=torch.bfloat16),
                            torch.zeros(1, 2, 2, 8, dtype=torch.bfloat16), index)
        restored = copy_prefix(torch, saved, 'cpu')
        for index in range(2):
            key = torch.full((1, 2, 1, 8), 7 + index, dtype=torch.bfloat16)
            value = key + 2
            actual = restored.update(key, value, index)
            control = expected.update(key, value, index)
            assert all(torch.equal(a, b) for a, b in zip(actual, control, strict=True))
        assert_same(restored, expected)
        assert_same(saved, populated())
        assert saved.layers[0]._sliding_window_tensor.item() == 4


def test_copied_branch_reset_cannot_modify_the_retained_prefix():
    with torch.no_grad():
        saved = copy_prefix(torch, populated(), 'cpu')
        branch = copy_prefix(torch, saved, 'cpu')
        branch.reset()
        assert_same(saved, populated())
        assert branch.layers[0].get_seq_length() == 0


def test_cache_copy_rejects_unsupported_lifetimes():
    with pytest.raises(ValueError, match='Inference-only'):
        copy_prefix(torch, populated(), 'cpu')
    with torch.no_grad():
        with pytest.raises(ValueError, match='initialized'):
            copy_prefix(torch, DynamicCache(), 'cpu')
        recorded = populated()
        recorded.layers[0].record_past = True
        with pytest.raises(ValueError, match='past recording'):
            copy_prefix(torch, recorded, 'cpu')
