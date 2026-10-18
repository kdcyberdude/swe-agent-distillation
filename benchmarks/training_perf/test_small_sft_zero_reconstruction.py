"""Exact zero-row semantics and conservation of the three credited gradient GEMMs."""
import pytest
import torch

from benchmarks.training_perf import small_sft_zero_reconstruction as candidate
from benchmarks.training_perf.test_small_sft_util50_mlp import CPUKernel, load


@pytest.mark.parametrize('support', ['dense', 'partial', 'zero'])
def test_native_values_and_full_size_gradient_products(support):
    torch.manual_seed(19)
    fast = load('small_sft_util50_bf16_lean_epilogues.py')
    fast.gate._kernel = CPUKernel()
    x = torch.randn(1, 9, 5, dtype=torch.bfloat16)
    weights = tuple(torch.randn(*shape, dtype=torch.bfloat16) / 8
                    for shape in ((7, 5), (7, 5), (5, 7)))
    incoming = torch.randn_like(x)
    if support == 'partial':
        incoming[:, [0, 2, 3, 4, 5, 6, 8]] = 0
    elif support == 'zero':
        incoming.zero_()
    expected = fast.input_vjp(torch, x, incoming, *weights)
    calls = []
    original = fast.product

    def product(t, value, weight):
        calls.append(tuple(value.shape))
        return original(t, value, weight)
    fast.product = product
    before_x, before_incoming = x.clone(), incoming.clone()
    actual = candidate.input_vjp(torch, fast, x, incoming, weights)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert [shape[1] for shape in calls[-3:]] == [9, 9, 9]
    assert len(calls) == (3 if support == 'zero' else 5)
    if support == 'partial':
        assert [shape[1] for shape in calls[:2]] == [2, 2]
    assert torch.equal(x, before_x) and torch.equal(incoming, before_incoming)
    assert torch.isfinite(actual).all()
