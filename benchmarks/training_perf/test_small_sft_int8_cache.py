"""CPU dispatch/storage checks; actual fused arithmetic requires CUDA qualification."""
import sys

import pytest
import torch

from benchmarks.training_perf import small_sft_int8_cache as codec
from benchmarks.training_perf import small_sft_int8_cache_probe as reference
from benchmarks.training_perf import small_sft_int8_cache_fused_probe as probe


class Kernel:
    def __init__(self, run):
        self.run = run

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            assert kwargs == dict(num_warps=4, enable_fp_fusion=False)
            self.run(grid, *args)
        return launch


@pytest.mark.parametrize('length', [1, 255, 256, 257, 1025])
def test_owned_ragged_storage_and_strided_dispatch(monkeypatch, length):
    calls = []

    def pack(grid, x, codes, scale, count):
        assert x.is_contiguous() and count == length and grid == ((length + 255) // 256,)
        values, scales, _ = reference.pack(torch, x)
        codes.copy_(values); scale.copy_(scales)
        calls.append('pack')

    def unpack(grid, codes, scale, result, count):
        assert count == length and grid == ((length + 1023) // 1024,)
        result.copy_(reference.unpack(torch, (codes, scale, result.shape)))
        calls.append('unpack')

    monkeypatch.setattr(codec, 'kernels', lambda: (Kernel(pack), Kernel(unpack)))
    value = torch.randn(length * 2, dtype=torch.bfloat16, requires_grad=True)[::2]
    old = value.detach().clone()
    packed = codec.pack(torch, value)
    actual = codec.unpack(torch, packed)
    torch.testing.assert_close(actual, reference.unpack(torch, reference.pack(torch, old)), rtol=0, atol=0)
    assert torch.equal(value, old) and actual.data_ptr() != value.data_ptr()
    assert actual.grad_fn is None
    assert reference.stored_bytes([(packed, packed)]) == 2 * ((length + 255) // 256) * 260
    assert calls == ['pack', 'unpack']


def test_admission_and_probe_restores_parent_on_help(monkeypatch):
    with pytest.raises(ValueError, match='BF16'):
        codec.pack(torch, torch.zeros(5))
    old = reference.pack, reference.unpack
    monkeypatch.setattr(sys, 'argv', ['fused-int8-cache', '--help'])
    with pytest.raises(SystemExit) as error:
        probe.main()
    assert error.value.code == 0
    assert (reference.pack, reference.unpack) == old
