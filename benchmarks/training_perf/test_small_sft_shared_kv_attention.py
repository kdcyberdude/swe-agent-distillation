"""Shared-KV VJP agrees with ideal GQA derivatives across ragged query blocks."""
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import small_sft_shared_kv_attention as shared
from benchmarks.training_perf.test_small_sft_util50_workspace import Kernel


@pytest.mark.parametrize('chunk', [4, 8, 16])
def test_shared_kv_vjp_against_independent_autograd(chunk):
    torch.manual_seed(331)
    length, heads, dim = 17, 8, 5
    q = (torch.randn(1, length, heads, dim) / 4).bfloat16()
    k, v = [(torch.randn(1, length, 1, dim) / 4).bfloat16().expand(-1, -1, heads, -1) for _ in range(2)]
    incoming = (torch.randn_like(q.float()) / 4).bfloat16()
    leaves = [x.float().detach().requires_grad_(True) for x in (q, k[:, :, :1], v[:, :, :1])]
    qf, kf, vf = [x.transpose(1, 2) for x in leaves]
    logits = qf @ kf.transpose(-1, -2)
    allowed = torch.arange(length)[:, None] >= torch.arange(length)[None, :]
    logits = logits.masked_fill(~allowed, -float('inf'))
    lse = logits.logsumexp(-1)
    output = (logits.softmax(-1) @ vf).transpose(1, 2)
    expected = torch.autograd.grad(output, leaves, incoming.float())

    def delta(out, inc, dst, *args, **kwargs):
        dst.copy_((out.float() * inc.float()).sum(-1).squeeze(0).T)

    def pack(query, key, value, inc, lse, d, p, ds, n, rows, end, start, *args, **kwargs):
        qt, kt, vt, gt = [t.transpose(1, 2).squeeze(0).float()
                          for t in (query[:, start:end], key[:, :end], value[:, :end], inc[:, start:end])]
        prob = (qt @ kt.transpose(-1, -2) - lse.squeeze(0)[:, start:end, None]).exp()
        prob *= torch.arange(end)[None, :] <= torch.arange(start, end)[:, None]
        p.copy_(prob)
        ds.copy_(prob * (gt @ vt.transpose(-1, -2) - d[:, start:end, None]))

    shapes = []
    def accumulate(t, out, left, right):
        shapes.append(tuple(out.shape))
        out.add_(left.float().transpose(-1, -2) @ right.float())

    score = SimpleNamespace(kernel=lambda: Kernel(pack), _accumulate=accumulate)
    actual = shared.vjp(torch, score, Kernel(delta), incoming, q, k, v, output.detach().bfloat16(),
                        lse.detach(), chunk=chunk, columns=64, warps=4)
    for a, b in zip(actual, expected):
        b = b.transpose(1, 2)
        assert a.shape == b.shape
        error = a.float() - b
        assert error.norm() / b.norm() < .02
        assert error.abs().max() / b.abs().max() < .20
    assert shapes == [(1, min(start + chunk, length), dim)
                      for start in range(0, length, chunk) for _ in range(2)]


def test_explicit_admission_required():
    with pytest.raises(ValueError, match='Explicit'):
        shared.create(None)
