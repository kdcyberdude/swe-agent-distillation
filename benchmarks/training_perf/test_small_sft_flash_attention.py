"""CPU dispatch, repeat-KV reduction, and checkpoint-cache composition."""
import importlib.util
from pathlib import Path

import pytest
import torch
from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts

spec = importlib.util.spec_from_file_location('flash_local', Path(__file__).with_name('small_sft_flash_attention.py'))
operation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(operation)


@pytest.fixture
def cpu_flash():
    calls = []

    def forward(q, k, v, cu_q, cu_k, max_q, max_k, dropout, causal,
                debug, *, scale=None, window_size_left=None, window_size_right=None,
                seqused_k=None, alibi_slopes=None):
        assert dropout == 0. and causal and not debug and scale == 1.
        assert window_size_left == 511 and window_size_right == 0
        assert cu_q is None and cu_k is None and max_q == max_k == q.shape[1]
        assert k.is_contiguous() and v.is_contiguous()
        calls.append('forward')
        return (q * k + v, torch.zeros(q.shape[0], q.shape[2], q.shape[1]),
                torch.zeros((), dtype=torch.int64), torch.zeros((), dtype=torch.int64),
                torch.empty(0))

    def backward(g, q, k, v, out, lse, cu_q, cu_k, max_q, max_k,
                 dropout, causal, seed, offset, *, scale=None,
                 window_size_left=None, window_size_right=None):
        assert dropout == 0. and causal and scale == 1.
        assert window_size_left == 511 and window_size_right == 0
        assert cu_q is None and cu_k is None and max_q == max_k == q.shape[1]
        calls.append('backward')
        return g * k, g * q, g

    library = torch.library.Library('aten', 'IMPL', 'CPU')
    try:
        library.impl('_flash_attention_forward', forward)
        library.impl('_flash_attention_backward', backward)
        yield calls
    finally:
        library._destroy()


def apply_cpu(q, k, v):
    # Bypass only the CUDA guard; keep the actual Function and HF KV graph.
    attention = operation.create(torch, mask=None, enabled=True)
    closure = dict(zip(attention.__code__.co_freevars,
                       (cell.cell_contents for cell in attention.__closure__)))
    fn = closure['Flash']
    assert 'mask' not in fn.forward.__code__.co_freevars
    def repeat(t):
        return t[:, :, None].expand(-1, -1, 8, -1, -1).reshape(
            1, 8, t.shape[2], 256).transpose(1, 2).contiguous()
    return fn.apply(q.transpose(1, 2), repeat(k), repeat(v)).transpose(1, 2)


@pytest.mark.parametrize('needs_k', [False, True])
@pytest.mark.parametrize('cache', [False, True])
def test_checkpoint_and_bf16_shared_kv_reduction(cpu_flash, needs_k, cache):
    results = []
    for candidate in (False, True):
        torch.manual_seed(71)
        q = torch.randn(1, 8, 7, 256, dtype=torch.bfloat16).requires_grad_()
        k = torch.randn(1, 1, 7, 256, dtype=torch.bfloat16).requires_grad_(needs_k)
        v = torch.randn_like(k).requires_grad_()
        def compute(q, k, v):
            output = apply_cpu(q, k, v) if candidate else q * k + v
            return output.square()
        kwargs = {'use_reentrant': False}
        if cache:
            kwargs['context_fn'] = lambda: create_selective_checkpoint_contexts(
                [torch.ops.aten._flash_attention_forward.default])
        output = checkpoint(compute, q, k, v, **kwargs)
        output.sum().backward()
        results.append((output.detach(), q.grad, k.grad, v.grad))
    for control, result in zip(*results):
        assert (control is None and result is None) or torch.equal(control, result)
    assert cpu_flash.count('backward') == 1
    assert cpu_flash.count('forward') == (1 if cache else 2)


def test_explicit_optin():
    with pytest.raises(ValueError, match='Explicit'):
        operation.create(torch, mask=None)
