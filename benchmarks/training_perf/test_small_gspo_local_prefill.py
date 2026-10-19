"""Local-prefill admission rejects masks the native flash primitive cannot encode."""
import importlib.util
from pathlib import Path

import pytest


@pytest.mark.parametrize('batch', [1, 2])
def test_complete_causal_window_mask_and_rejected_holes(batch):
    import torch
    spec = importlib.util.spec_from_file_location('local_prefill_probe',
        Path(__file__).parent/'small_gspo/local_prefill_probe.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    length = 1031
    query, key = torch.empty(batch, 8, length, 256), torch.empty(batch, 1, length, 256)
    positions = torch.arange(length)
    mask = ((positions[None, :] <= positions[:, None])
        & (positions[None, :] > positions[:, None]-512))[None, None]
    module.validate_mask(torch, mask, query, key)
    additive = torch.zeros_like(mask, dtype=torch.float32).masked_fill(~mask, float('-inf'))
    module.validate_mask(torch, additive, query, key)
    hole = mask.expand(batch, 1, length, length).clone()
    hole[-1, 0, -1, -1] = False
    with pytest.raises(ValueError, match='differs'):
        module.validate_mask(torch, hole, query, key)
    bias = additive.clone()
    bias[0, 0, 511, 1] = .1
    with pytest.raises(ValueError, match='Soft attention'):
        module.validate_mask(torch, bias, query, key)
    assert not torch.cuda.is_initialized()


def test_global_mask_excludes_unused_cache_capacity_and_prompt_holes():
    import torch
    spec = importlib.util.spec_from_file_location('local_prefill_probe',
        Path(__file__).parent/'small_gspo/local_prefill_probe.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    query, key = torch.empty(2, 8, 517, 512), torch.empty(2, 1, 601, 512)
    mask = (torch.arange(601)[None, :] <= torch.arange(517)[:, None])[None, None]
    module.validate_mask(torch, mask, query, key, window=None)
    for coordinate in [(516, 517), (3, 2)]:
        changed = mask.clone()
        changed[0, 0, coordinate[0], coordinate[1]] = ~changed[0, 0, coordinate[0], coordinate[1]]
        with pytest.raises(ValueError, match='differs'):
            module.validate_mask(torch, changed, query, key, window=None)
    assert not torch.cuda.is_initialized()
