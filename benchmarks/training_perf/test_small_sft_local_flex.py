"""Mask boundaries and full VJP adapter; independent FP64 oracle is reused."""
from pathlib import Path
import torch

import small_sft_local_flex as candidate


def test_mask_includes_exact_512_keys_self_and_natural_tail():
    q = torch.tensor([0, 511, 512, 32139])[:, None]
    k = torch.arange(32140)[None, :]
    actual = candidate.local_mask(0, 0, q, k)
    assert actual.sum(-1).tolist() == [1, 512, 512, 512]
    assert actual[2, 1] and not actual[2, 0] and not actual[2, 513]
    assert actual[-1, -1]


def test_layout_adapter_full_gradients_without_mutating_callers():
    torch.manual_seed(282)
    engine = object.__new__(candidate.Engine)
    engine.torch = torch
    def output(q, k, v):
        rows = torch.arange(q.shape[2])
        mask = candidate.local_mask(0, 0, rows[:, None], rows[None, :])
        return (q@k.transpose(-1, -2)).masked_fill(~mask, -torch.inf).softmax(-1)@v
    engine.output = output
    inputs = [torch.randn(1, 7, 8, 4, dtype=torch.float64) for _ in range(3)]
    incoming = torch.randn_like(inputs[0])
    expected_inputs = [x.clone().requires_grad_() for x in inputs]
    expected_y = output(*(x.transpose(1, 2) for x in expected_inputs)).transpose(1, 2)
    expected = torch.autograd.grad(expected_y, expected_inputs, incoming)
    with torch.no_grad():
        actual_y, actual = engine.forward_backward(*inputs, incoming)
        _, zero = engine.forward_backward(*inputs, torch.zeros_like(incoming))
    torch.testing.assert_close(actual_y, expected_y, rtol=0, atol=0)
    for observed, ref in zip(actual, expected):
        torch.testing.assert_close(observed, ref, rtol=0, atol=0)
    assert all(not bool(x.count_nonzero()) for x in zero)
    assert all(x.grad is None and not x.requires_grad for x in inputs)
    worker = Path(__file__).with_name('small_sft_local_flex_run.py')
    compile(worker.read_text(), str(worker), 'exec')
    assert not torch.cuda.is_initialized()
