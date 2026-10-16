"""CPU graph, stride, and frozen-weight checks; CUDA arithmetic is separate."""
import importlib.util
from pathlib import Path

import pytest
import torch
from torch.utils.checkpoint import checkpoint

spec = importlib.util.spec_from_file_location('rms20', Path(__file__).with_name('small_sft_rmsnorm.py'))
rms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rms)


class Kernel:
    def __init__(self, function):
        self.function = function
    def __getitem__(self, grid):
        return self.function


@pytest.fixture
def cpu_kernels(monkeypatch):
    def forward(x, w, y, s, r, h, t, d, xb, xh, xt, scale, eps, block, **kwargs):
        assert (xb, xh, xt) == x.stride()[:3] and kwargs['enable_fp_fusion'] is False
        values = x.float()
        ss = values.square().mean(-1, keepdim=True) + eps
        rr = ss.pow(-.5)
        result = values * rr
        if scale:
            result = result * w.float()
        y.copy_(result.reshape(y.shape).to(y.dtype))
        s.copy_(ss.reshape(-1))
        r.copy_(rr.reshape(-1))
    def backward(g, x, w, s, r, dx, h, t, d, xb, xh, xt, gb, gh, gt, gd,
                 scale, block, **kwargs):
        assert (xb, xh, xt) == x.stride()[:3] and (gb, gh, gt, gd) == g.stride()
        values = x.float()
        incoming = g.float() * w.float() if scale else g.float()
        ds = (incoming * values).sum(-1, keepdim=True) * -.5 * s.reshape(x.shape[:-1] + (1,)).pow(-1.5)
        result = incoming * r.reshape(x.shape[:-1] + (1,)) + (ds / d * 2) * values
        dx.copy_(result.reshape(dx.shape).to(dx.dtype))
    monkeypatch.setattr(rms, 'kernels', lambda: (Kernel(forward), Kernel(backward)))


@pytest.mark.parametrize('dimension', [256, 512, 1536])
@pytest.mark.parametrize('scale', [False, True])
@pytest.mark.parametrize('checkpointed', [False, True])
def test_noncontiguous_norm_input_and_checkpoint_graph(cpu_kernels, dimension, scale, checkpointed):
    torch.manual_seed(871)
    represented = torch.randn(1, 7, 3, dimension, dtype=torch.bfloat16).transpose(1, 2)
    weight = torch.randn(dimension, dtype=torch.bfloat16) if scale else None
    incoming = torch.randn_like(represented)
    fn = rms.create(torch, enabled=True)
    closure = dict(zip(fn.__code__.co_freevars, (cell.cell_contents for cell in fn.__closure__)))
    results = []
    for candidate in (False, True):
        inputs = represented.detach().requires_grad_()
        def compute(x):
            if candidate:
                return closure['RMS'].apply(x, weight, 1e-6)
            output = x.float() * (x.float().square().mean(-1, keepdim=True) + 1e-6).pow(-.5)
            if scale:
                output = output * weight.float()
            return output.to(x.dtype)
        output = checkpoint(compute, inputs, use_reentrant=False) if checkpointed else compute(inputs)
        output.backward(incoming)
        results.append((output.detach(), inputs.grad))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    torch.testing.assert_close(results[0][1], results[1][1], rtol=.01, atol=.001)
    assert weight is None or weight.grad is None


def test_explicit_admission_required():
    with pytest.raises(ValueError, match='Explicit'):
        rms.create(torch)
