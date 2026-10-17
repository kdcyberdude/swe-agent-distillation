"""Physical transpose layout preserves native BF16 boundaries and the VJP sum."""
import torch

from benchmarks.training_perf.small_sft_mlp_layout_probe import input_vjp
from benchmarks.training_perf.test_small_sft_util50_mlp import load, CPUKernel


def test_packed_transposes_preserve_values_and_ragged_input_vjp():
    fast = load('small_sft_util50_bf16_lean_epilogues.py')
    fast.gate._kernel = CPUKernel()
    torch.manual_seed(81)
    x = torch.randn((1, 13, 5), dtype=torch.bfloat16)
    incoming = torch.randn_like(x)
    weights = [torch.randn(shape, dtype=torch.bfloat16) for shape in [(11, 5), (11, 5), (5, 11)]]
    packed = [w.T.contiguous() for w in weights]
    snapshots = [t.clone() for t in [x, incoming, *weights, *packed]]
    for w, p in zip(weights, packed):
        assert torch.equal(w.T, p) and p.is_contiguous() and p.data_ptr() != w.data_ptr()
    actual = torch.cat([input_vjp(torch, fast, part, dy, weights, packed)
                        for part, dy in zip(x.split(4, 1), incoming.split(4, 1))], 1)
    expected = fast.input_vjp(torch, x, incoming, *weights)
    assert torch.equal(actual, expected)
    assert all(torch.equal(t, snapshot) for t, snapshot in zip([x, incoming, *weights, *packed], snapshots))
