"""CPU semantics for the actor candidate's masks and grouped FP64 gate."""
import importlib.util
from pathlib import Path

import pytest


def binding():
    spec = importlib.util.spec_from_file_location('gspo_grouped_decode_binding',
        Path(__file__).parent/'small_gspo/grouped_decode_binding.py')
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


@pytest.mark.parametrize('batch', [1, 2])
def test_grouped_fp64_reference_preserves_distinct_masks(batch, tmp_path):
    import torch
    module = binding()
    generator = torch.Generator().manual_seed(51017)
    q = (torch.randn(batch, 8, 1, 512, generator=generator)*.1).bfloat16()
    k, v = [(torch.randn(batch, 1, 17, 512, generator=generator)*.1).bfloat16() for _ in range(2)]
    mask = (torch.arange(17)[None, :] < torch.tensor([13, 7][:batch])[:, None])[:, None, None]
    native = torch.nn.functional.scaled_dot_product_attention(q, k.repeat_interleave(8, 1),
        v.repeat_interleave(8, 1), attn_mask=mask, dropout_p=0., scale=1.)
    report = module.qualify(torch, q, k, v, mask, native, native, tmp_path, 4)
    assert report['passed']
    assert report['actual_actor_inputs']
    assert torch.equal(module.allowed_mask(torch, mask, q, k), mask)
    assert not torch.cuda.is_initialized()


def test_actor_mask_keeps_exclusions_and_rejects_soft_bias():
    import torch
    module = binding()
    q, k = torch.empty(2, 8, 1, 512), torch.empty(2, 1, 3, 512)
    mask = torch.tensor([0., float('-inf'), torch.finfo(torch.float32).min])[None, None, None]
    assert module.allowed_mask(torch, mask, q, k).tolist() == [[[[True, False, False]]]]*2
    with pytest.raises(ValueError, match='soft additive'):
        module.allowed_mask(torch, mask.masked_fill(mask == 0, .25), q, k)
    with pytest.raises(ValueError, match='one-query'):
        module.allowed_mask(torch, torch.zeros(2, 1, 2, 3), q, k)
    assert not torch.cuda.is_initialized()
