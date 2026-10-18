"""Native BF16 rotary boundaries and checkpoint/autograd composition on CPU."""
import pytest
import torch
from torch.utils.checkpoint import checkpoint

from benchmarks.training_perf import small_sft_norm_rope as candidate
from benchmarks.training_perf.test_small_sft_rmsnorm import Kernel


def rotate(x):
    a, b = x.chunk(2, -1)
    return torch.cat((-b, a), -1)


@pytest.fixture
def cpu_kernels(monkeypatch):
    def forward(x, w, c, s, y, var, rstd, tokens, heads, dim, xt, xh, ct, st, eps, **kwargs):
        assert (xt, xh) == x.stride()[1:3] and kwargs['enable_fp_fusion'] is False
        values = x.float()
        variance = values.square().mean(-1, keepdim=True) + eps
        reciprocal = variance.pow(-.5)
        n = (values * reciprocal * w.float()).bfloat16()
        y.copy_(n * c.unsqueeze(2) + rotate(n) * s.unsqueeze(2))
        var.copy_(variance.reshape(-1))
        rstd.copy_(reciprocal.reshape(-1))

    def backward(g, x, w, c, s, var, rstd, dx, tokens, heads, dim, xt, xh, gt, gh, ct, st, **kwargs):
        assert (xt, xh) == x.stride()[1:3] and (gt, gh) == g.stride()[1:3]
        direct = g * c.unsqueeze(2)
        first, second = (g * s.unsqueeze(2)).chunk(2, -1)
        incoming = (direct + torch.cat((second, -first), -1)).float() * w.float()
        values = x.float()
        variance = var.reshape(x.shape[:-1] + (1,))
        reciprocal = rstd.reshape(x.shape[:-1] + (1,))
        ds = (incoming * values).sum(-1, keepdim=True) * -.5 * variance.pow(-1.5)
        dx.copy_((incoming * reciprocal + (ds / dim * 2) * values).bfloat16())

    monkeypatch.setattr(candidate, 'kernels', lambda: (Kernel(forward), Kernel(backward)))


@pytest.mark.parametrize('dim,heads', [(256, 1), (256, 8), (512, 8)])
@pytest.mark.parametrize('checkpointed', [False, True])
def test_native_boundaries_with_strided_inputs_and_nonsymmetric_rotary(cpu_kernels, dim, heads, checkpointed):
    torch.manual_seed(821)
    represented = torch.randn((1, 14, heads, dim), dtype=torch.bfloat16)[:, ::2]
    weight = torch.randn(dim, dtype=torch.bfloat16)
    cosine, sine = [torch.randn((1, 7, dim), dtype=torch.bfloat16) for _ in range(2)]
    incoming = torch.randn((1, 14, heads, dim), dtype=torch.bfloat16)[:, ::2]
    operation = candidate.create(torch, enabled=True)
    closure = dict(zip(operation.__code__.co_freevars, (c.cell_contents for c in operation.__closure__)))
    outputs = []
    for fused in (False, True):
        x = represented.detach().requires_grad_(True)

        def compute(x):
            if fused:
                return closure['NormRotary'].apply(x, weight, cosine, sine, 1e-6)
            # Native Gemma converts once before branching into value/stat paths.
            values = x.float()
            n = (values * (values.square().mean(-1, keepdim=True) + 1e-6).pow(-.5) * weight.float()).bfloat16()
            return n * cosine.unsqueeze(2) + rotate(n) * sine.unsqueeze(2)

        y = checkpoint(compute, x, use_reentrant=False) if checkpointed else compute(x)
        dx = torch.autograd.grad(y, x, incoming)[0]
        outputs.append((y.detach(), dx))
    assert torch.equal(outputs[0][0], outputs[1][0])
    torch.testing.assert_close(outputs[0][1], outputs[1][1], rtol=.01, atol=.001)
    assert weight.grad is None


def test_installed_attention_binding_is_surgical_and_restores():
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    original = gemma.Gemma4TextAttention.forward
    with candidate.binding(torch, gemma, enabled=True):
        assert gemma.Gemma4TextAttention.forward is not original
        assert gemma.Gemma4TextAttention.forward.__globals__['_norm_rope']
    assert gemma.Gemma4TextAttention.forward is original


def test_explicit_admission_required():
    with pytest.raises(ValueError, match='Explicit'):
        candidate.create(torch)
