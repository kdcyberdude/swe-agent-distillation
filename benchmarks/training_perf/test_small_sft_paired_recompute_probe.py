"""Paired reconstruction keeps ragged, strided native BF16 boundaries and weights."""
import sys

import pytest
import torch

from benchmarks.training_perf import small_sft_paired_recompute_probe as candidate
from benchmarks.training_perf.test_small_sft_util50_mlp import CPUKernel, load


@pytest.mark.parametrize('cold', [False, True])
@pytest.mark.parametrize('strided', [False, True])
def test_paired_reconstruction_preserves_native_vjp(monkeypatch, cold, strided):
    fast = load('small_sft_util50_bf16_lean_epilogues.py')
    fast.gate._kernel = CPUKernel()
    torch.manual_seed(804)
    source = torch.randn((1, 26 if strided else 13, 5), dtype=torch.bfloat16)
    x = source[:, ::2] if strided else source
    incoming = torch.randn_like(x)
    weights = [torch.randn(shape, dtype=torch.bfloat16) for shape in [(11, 5), (11, 5), (5, 11)]]
    packed = None if cold else torch.stack(weights[:2])
    snapshots = [t.clone() for t in [x, incoming, *weights]]
    expected = fast.input_vjp(torch, x, incoming, *weights)
    calls, products = [], []
    bmm, product = torch.bmm, fast.product
    def recorded(left, right):
        calls.append((left.shape[0], left.stride(0), left.dtype, right.dtype))
        return bmm(left, right)
    def recorded_product(t, a, w):
        products.append((a.dtype, w.dtype))
        return product(t, a, w)
    monkeypatch.setattr(torch, 'bmm', recorded)
    monkeypatch.setattr(fast, 'product', recorded_product)
    actual = torch.cat([candidate.input_vjp(torch, fast, part, dy, weights, packed)
                        for part, dy in zip(x.split(4, 1), incoming.split(4, 1))], 1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert calls == [(2, 0, torch.bfloat16, torch.bfloat16)] * 4
    assert products == [(torch.bfloat16, torch.bfloat16)] * 12
    assert all(torch.equal(t, old) for t, old in zip([x, incoming, *weights], snapshots))


def test_probe_factory_and_help_require_no_GPU(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['paired-probe', '--help'])
    with pytest.raises(SystemExit) as error:
        candidate.main()
    assert error.value.code == 0
