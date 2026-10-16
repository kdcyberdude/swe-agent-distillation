"""Native-primal caching, observable backward, and BF16 shared-KV graph."""
from pathlib import Path
import importlib.util

import pytest
import torch
from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts
from torch.utils._python_dispatch import TorchDispatchMode

spec = importlib.util.spec_from_file_location('bmm_global', Path(__file__).with_name('small_sft_bmm_attention.py'))
operation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(operation)


@pytest.fixture
def cpu_operation(monkeypatch):
    calls = []
    def forward(q, k, v, bias, cu_q, cu_k, max_q, max_k, dropout, mask_type,
                compute_lse=False, *, scale=None, seqlen_k=None, window_size=None):
        assert dropout == 0. and mask_type == 1 and compute_lse and scale == 1.
        assert bias is cu_q is cu_k is max_q is max_k is None
        calls.append('forward')
        return (q * k + v, torch.zeros(q.shape[0], q.shape[2], q.shape[1]),
                torch.zeros((), dtype=torch.int64), torch.zeros((), dtype=torch.int64), q.shape[1], k.shape[1])
    def vjp(torch, incoming, q, k, v, output, lse):
        calls.append('backward')
        return incoming * k, incoming * q, incoming.clone()
    monkeypatch.setattr(operation, '_vjp', vjp)
    library = torch.library.Library('aten', 'IMPL', 'CPU')
    try:
        library.impl('_efficient_attention_forward', forward)
        yield calls
    finally:
        library._destroy()


def apply_cpu(q, k, v):
    attention = operation.create(torch, enabled=True)
    closure = dict(zip(attention.__code__.co_freevars, (c.cell_contents for c in attention.__closure__)))
    fn = closure['Global']
    def repeat(t):
        return t[:, :, None].expand(-1, -1, 8, -1, -1).reshape(1, 8, t.shape[2], 512).transpose(1, 2)
    return fn.apply(q.transpose(1, 2), repeat(k), repeat(v)).transpose(1, 2)


@pytest.mark.parametrize('needs_k', [False, True])
@pytest.mark.parametrize('cache', [False, True])
def test_native_cache_and_observable_backward_keep_shared_kv(cpu_operation, needs_k, cache):
    calls, observed, results = cpu_operation, [], []
    operation.create(torch, enabled=True)
    class Meter(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.small_sft.global_bmm_backward.default:
                observed.append(tuple(args[1].shape))
            return func(*args, **(kwargs or {}))
    for candidate in (False, True):
        torch.manual_seed(8441)
        q = torch.randn(1, 8, 7, 512, dtype=torch.bfloat16).requires_grad_()
        k = torch.randn(1, 1, 7, 512, dtype=torch.bfloat16).requires_grad_(needs_k)
        v = torch.randn_like(k).requires_grad_()
        def compute(q, k, v):
            y = apply_cpu(q, k, v) if candidate else q * k + v
            return y.square()
        kwargs = dict(use_reentrant=False)
        if cache:
            kwargs['context_fn'] = lambda: create_selective_checkpoint_contexts(
                [torch.ops.aten._efficient_attention_forward.default])
        y = checkpoint(compute, q, k, v, **kwargs)
        with Meter():
            y.sum().backward()
        results.append((y.detach(), q.grad, k.grad, v.grad))
    for a, b in zip(*results):
        assert (a is None and b is None) or torch.equal(a, b)
    assert calls.count('forward') == (1 if cache else 2)
    assert calls.count('backward') == 1 and observed == [(1, 7, 8, 512)]


def test_explicit_admission_required():
    with pytest.raises(ValueError, match='Explicit'):
        operation.create(torch)


def test_expanded_upstream_is_safe_for_contiguous_dimension_kernel(monkeypatch):
    class ReachedDelta(Exception):
        pass
    class Delta:
        def __getitem__(self, grid):
            def execute(output, incoming, *args, **kwargs):
                assert incoming.stride(-1) == 1
                assert torch.equal(incoming, torch.ones_like(output))
                raise ReachedDelta
            return execute
    monkeypatch.setattr(operation, 'kernels', lambda: (Delta(), None))
    query = torch.zeros(1, 7, 8, 512, dtype=torch.bfloat16)
    incoming = torch.ones((), dtype=query.dtype).expand_as(query)
    assert incoming.stride(-1) == 0
    with pytest.raises(ReachedDelta):
        operation._vjp(torch, incoming, query, query, query, query, torch.zeros(1, 8, 7))
    assert incoming.stride(-1) == 0
