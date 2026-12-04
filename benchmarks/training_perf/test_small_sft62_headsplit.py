import torch

import small_sft62_headsplit_forward as candidate


def test_head_partition_covers_full_primal_and_weighted_shared_kv_gradients():
    generator = torch.Generator().manual_seed(773)
    q, k, v = [torch.randn(1, heads, 19, 512, generator=generator,
        dtype=torch.bfloat16).double().requires_grad_() for heads in (8, 1, 1)]
    g = torch.randn(1, 8, 19, 512, generator=generator, dtype=torch.float64)/2027
    mask = torch.arange(19)[:, None] < torch.arange(19)[None, :]
    def original():
        scores = q @ k.transpose(-1, -2)
        return torch.softmax(scores.masked_fill(mask, -torch.inf), -1) @ v
    def partitioned():
        halves = []
        for group in range(2):
            score = torch.zeros(1, 8, 19, 19, dtype=torch.float64)
            for part in range(8):
                start = group*256+part*32
                score = score+q[..., start:start+32] @ k[..., start:start+32].transpose(-1, -2)
            halves.append(score)
        p = torch.softmax((halves[0]+halves[1]).masked_fill(mask, -torch.inf), -1)
        return torch.cat([p @ v[..., start:start+32] for start in range(0, 512, 32)], -1)
    before, actual = original(), partitioned()
    torch.testing.assert_close(actual, before, rtol=1e-12, atol=1e-12)
    native_grad = torch.autograd.grad(before, (q, k, v), g, retain_graph=True)
    actual_grad = torch.autograd.grad(actual, (q, k, v), g)
    for value, reference in zip(actual_grad, native_grad):
        torch.testing.assert_close(value, reference, rtol=1e-11, atol=1e-12)


def test_full_natural_ragged_launch_and_shared_kv_strides(monkeypatch):
    calls = []
    class Kernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                calls.append((grid, args, kwargs))
                return 'compiled'
            return launch
    monkeypatch.setattr(candidate, 'kernel', Kernel())
    q = torch.empty(1, 73, 8, 512, dtype=torch.bfloat16)
    k = torch.empty(1, 73, 1, 512, dtype=torch.bfloat16).expand_as(q)
    y, lse, launch = candidate.forward(torch, q, k, k)
    grid, args, options = calls[0]
    assert grid == (2, 8) and args[5:] == (73, 4096, 512, 512, 0, 512, 0)
    assert y.shape == q.shape and lse.shape == (1, 8, 73) and launch == 'compiled'
    assert options == dict(num_warps=8, num_stages=1, enable_fp_fusion=False)
