"""Storage bounds, detached lifetimes and independent BF16 autograd reconstruction."""
import sys
import weakref

import pytest
import torch

from benchmarks.training_perf import small_sft_int8_cache_probe as probe
from benchmarks.training_perf.test_small_sft_util50_mlp import CPUKernel, load


def test_zero_ragged_strided_blocks_and_nearest_even_ties():
    value = torch.zeros(2, 514, dtype=torch.bfloat16)[:, ::2]
    packed = probe.pack(torch, value)
    assert packed[0].shape == (3, 256)
    assert torch.equal(packed[1], torch.ones(3))
    assert not packed[0].count_nonzero()
    assert torch.equal(probe.unpack(torch, packed), value)
    value = torch.tensor([127., .5, 1.5, -.5, -1.5], dtype=torch.bfloat16)
    codes, scales, shape = probe.pack(torch, value)
    assert scales.tolist() == [1.]
    assert codes.reshape(-1)[:5].tolist() == [127, 0, 2, 0, -2]
    assert not codes.reshape(-1)[5:].count_nonzero()


def test_backing_storage_size_and_no_retained_producer_graph():
    value = torch.randn(262144, dtype=torch.bfloat16, requires_grad=True)
    ref = weakref.ref(value)
    packed = probe.pack(torch, value)
    assert probe.stored_bytes([(packed, packed)]) == 2 * (262144 + 1024 * 4)
    assert (262144 + 1024 * 4) / (262144 * 2) == .5078125
    assert all(t.grad_fn is None and not t.requires_grad for t in packed[:2])
    del value
    assert ref() is None


@pytest.mark.parametrize('strided', [False, True])
def test_owned_decompression_matches_independent_BF16_autograd_and_bank_reuse(strided):
    fast = load('small_sft_util50_bf16_lean_epilogues.py')
    fast.gate._kernel = CPUKernel()
    torch.manual_seed(623)
    raw = torch.randn(1, 26 if strided else 13, 5, dtype=torch.bfloat16)
    x = raw[:, ::2] if strided else raw
    incoming = torch.randn_like(x)
    weights = [torch.randn(shape, dtype=torch.bfloat16) for shape in [(11, 5), (11, 5), (5, 11)]]
    bank = probe.prepare(torch, fast, x, weights, 4)
    snapshots = [tuple((codes.clone(), scales.clone(), shape) for codes, scales, shape in pair) for pair in bank]
    expected = []
    for part, grad, pair in zip(x.split(4, 1), incoming.split(4, 1), bank):
        leaf = part.detach().requires_grad_(True)
        gate, up = [torch.nn.functional.linear(leaf, weight) for weight in weights[:2]]
        # Identity derivative through the two original projections, evaluated at
        # independently decompressed reconstruction values rather than native ones.
        g = probe.unpack(torch, pair[0]) + (gate - gate.detach())
        u = probe.unpack(torch, pair[1]) + (up - up.detach())
        y = torch.nn.functional.linear(torch.nn.functional.gelu(g, approximate='tanh') * u, weights[2])
        expected.append(torch.autograd.grad(y, leaf, grad)[0])
    expected = torch.cat(expected, 1)
    for _ in range(2):
        iterator = iter(bank)
        actual = torch.cat([probe.input_vjp(torch, fast, part, grad, weights, iterator)
                            for part, grad in zip(x.split(4, 1), incoming.split(4, 1))], 1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert all(torch.equal(a, b) for pair, old in zip(bank, snapshots)
                   for saved, snap in zip(pair, old) for a, b in zip(saved[:2], snap[:2]))


def test_invalid_input_and_real_probe_factory_help(monkeypatch):
    for value in (torch.zeros(3), torch.empty(0, dtype=torch.bfloat16)):
        with pytest.raises(ValueError, match='BF16'):
            probe.pack(torch, value)
    monkeypatch.setattr(sys, 'argv', ['int8-cache', '--help'])
    with pytest.raises(SystemExit) as error:
        probe.main()
    assert error.value.code == 0
