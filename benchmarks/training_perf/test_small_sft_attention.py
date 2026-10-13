"""CPU autograd/lifetime checks; these do not qualify CUDA attention arithmetic."""
import gc
import weakref

import pytest
import torch
from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts

import small_sft_attention as operation


@pytest.fixture
def cpu_attention():
    calls = []

    def forward(q, k, v, bias, cu_q, cu_k, max_q, max_k, dropout, mask_type,
                compute_lse=False, *, scale=None, seqlen_k=None, window_size=None):
        assert dropout == 0. and mask_type == 0 and compute_lse and scale == 1.
        assert torch.equal(bias[0, 0].isfinite(), torch.ones(q.shape[1], q.shape[1], dtype=torch.bool).tril())
        calls.append('forward')
        return (q * k + v, torch.zeros(q.shape[0], q.shape[2], q.shape[1]),
                torch.zeros((), dtype=torch.int64), torch.zeros((), dtype=torch.int64),
                q.shape[1], k.shape[1])

    def backward(g, q, k, v, bias, out, cu_q, cu_k, max_q, max_k, lse,
                 dropout, seed, offset, mask_type, bias_requires_grad, *,
                 scale=None, num_splits_key=None, window_size=None,
                 shared_storage_dqdkdv=False):
        assert bias is None and mask_type == 1 and not bias_requires_grad
        assert dropout == 0. and scale == 1. and window_size == 512
        calls.append('backward')
        return g * k, g * q, g, None

    library = torch.library.Library('aten', 'IMPL', 'CPU')
    try:
        library.impl('_efficient_attention_forward', forward)
        library.impl('_efficient_attention_backward', backward)
        yield calls
    finally:
        library._destroy()


def function(mask):
    attention = operation.create(torch, mask=mask, enabled=True)
    closure = dict(zip(attention.__code__.co_freevars,
                       (cell.cell_contents for cell in attention.__closure__)))
    return closure['NativeForwardWindowBackward']


def repeat(tensor):
    batch, heads, tokens, dimension = tensor.shape
    return tensor[:, :, None, :, :].expand(batch, heads, 8, tokens, dimension).reshape(
        batch, heads * 8, tokens, dimension)


def apply_cpu(mask, q, k, v):
    """Bypass only the CUDA caller guard; retain original Function and KV graph."""
    return function(mask).apply(q.transpose(1, 2), repeat(k).transpose(1, 2),
                                repeat(v).transpose(1, 2), mask).transpose(1, 2)


def inputs(needs_k=False):
    return [torch.randn(1, 8, 7, 256, dtype=torch.bfloat16).requires_grad_(),
            torch.randn(1, 1, 7, 256, dtype=torch.bfloat16).requires_grad_(needs_k),
            torch.randn(1, 1, 7, 256, dtype=torch.bfloat16).requires_grad_()]


@pytest.mark.parametrize('needs_k', [False, True])
@pytest.mark.parametrize('checkpoint_kind', ['none', 'nonreentrant', 'selective'])
def test_forward_gradients_and_mask_release(cpu_attention, needs_k, checkpoint_kind):
    results = []
    for candidate in (False, True):
        torch.manual_seed(771)
        qkv = inputs(needs_k)
        mask = torch.ones(1, 1, 7, 7, dtype=torch.bool).tril()
        ref = weakref.ref(mask)
        assert 'mask' not in function(mask).forward.__code__.co_freevars

        def compute(q, k, v, current_mask):
            output = apply_cpu(current_mask, q, k, v) if candidate else q * repeat(k) + repeat(v)
            return output.square()

        kwargs = {'use_reentrant': False}
        if checkpoint_kind == 'selective':
            kwargs['context_fn'] = lambda: create_selective_checkpoint_contexts(
                [torch.ops.aten._efficient_attention_forward.default])
        output = compute(*qkv, mask) if checkpoint_kind == 'none' else checkpoint(compute, *qkv, mask, **kwargs)
        output.backward(torch.ones_like(output))
        del mask
        gc.collect()
        assert output.grad_fn is not None and ref() is None
        results.append((output.detach(), [tensor.grad for tensor in qkv]))
    assert torch.equal(results[0][0], results[1][0])
    for original, candidate in zip(results[0][1], results[1][1]):
        assert (original is None and candidate is None) or torch.equal(original, candidate)
    assert cpu_attention.count('backward') == 1
    assert cpu_attention.count('forward') == (2 if checkpoint_kind == 'nonreentrant' else 1)


@pytest.mark.parametrize('length', [1, 8, 9, 512, 513])
def test_native_bias_alignment_preserves_causal_window(length):
    indices = torch.arange(length)
    mask = ((indices[:, None] >= indices[None, :]) &
            (indices[:, None] - indices[None, :] < 512))[None, None]
    bias = operation.prepare_bias(torch, mask, torch.bfloat16, 8)
    assert bias.shape == (1, 8, length, length)
    assert bias.dtype == torch.bfloat16
    assert all(stride % 8 == 0 for stride in bias.stride()[:-1])
    assert bias.stride(-1) == 1
    assert torch.equal(bias[0, 0].isfinite(), mask[0, 0])
    assert torch.equal(bias[0, 0][mask[0, 0]], torch.zeros_like(bias[0, 0][mask[0, 0]]))


def test_diagnostic_requires_explicit_selection():
    with pytest.raises(ValueError, match='Explicit'):
        operation.create(torch, mask=torch.ones(1, 1, 7, 7, dtype=torch.bool))
