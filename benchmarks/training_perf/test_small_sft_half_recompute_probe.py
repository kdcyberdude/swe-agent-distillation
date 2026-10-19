"""Only redundant gate/up products change precision; useful VJPs keep BF16."""
import pytest
import torch

from benchmarks.training_perf.small_sft_half_recompute_probe import input_vjp
from benchmarks.training_perf.test_small_sft_util50_mlp import CPUKernel, load


def test_half_reconstruction_keeps_three_input_gradient_products_bf16(monkeypatch):
    fast = load('small_sft_util50_bf16_lean_epilogues.py')
    fast.gate._kernel = CPUKernel()
    native = fast.product
    calls = []

    def product(torch, x, w):
        calls.append((x.dtype, w.dtype))
        return native(torch, x, w)

    monkeypatch.setattr(fast, 'product', product)
    torch.manual_seed(97)
    x = torch.randn((1, 13, 5), dtype=torch.bfloat16)
    incoming = torch.randn_like(x)
    weights = [torch.randn(shape, dtype=torch.bfloat16) for shape in [(11, 5), (11, 5), (5, 11)]]
    copies = [w.clone() for w in weights]
    previous = torch.backends.cuda.matmul.allow_fp16_accumulation
    result = input_vjp(torch, fast, x, incoming, weights, [w.half() for w in weights[:2]])
    assert result.dtype == torch.bfloat16 and torch.isfinite(result).all()
    assert calls == [(torch.bfloat16, torch.bfloat16)] * 3
    assert torch.backends.cuda.matmul.allow_fp16_accumulation == previous
    assert all(torch.equal(w, before) for w, before in zip(weights, copies))


def test_half_reconstruction_restores_flag_after_failed_product(monkeypatch):
    previous = torch.backends.cuda.matmul.allow_fp16_accumulation

    def failed(*args):
        assert torch.backends.cuda.matmul.allow_fp16_accumulation is True
        raise RuntimeError('product failed')

    monkeypatch.setattr(torch.nn.functional, 'linear', failed)
    x = torch.zeros((1, 2, 5), dtype=torch.bfloat16)
    weights = [torch.zeros(shape, dtype=torch.bfloat16) for shape in [(11, 5), (11, 5), (5, 11)]]
    with pytest.raises(RuntimeError, match='product failed'):
        input_vjp(torch, None, x, x, weights, [w.half() for w in weights[:2]])
    assert torch.backends.cuda.matmul.allow_fp16_accumulation == previous
