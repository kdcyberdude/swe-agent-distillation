from copy import deepcopy
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip('torch')
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e4b_sparse_mlp import apply_sparse_mlp


class PointwiseLoRA(torch.nn.Module):
    """Frozen bases plus six nonzero adapters, with PEFT's output dtype boundary."""
    def __init__(self, mixed=False):
        super().__init__()
        generator = torch.Generator().manual_seed(17)
        base_dtype = torch.bfloat16 if mixed else torch.float64
        adapter_dtype = torch.float32 if mixed else torch.float64
        for name, shape in [('gate', (7, 5)), ('up', (7, 5)), ('down', (5, 7))]:
            self.register_buffer(name, (torch.randn(shape, generator=generator) * .2).to(base_dtype))
        self.adapters = torch.nn.ParameterList([
            torch.nn.Parameter((torch.randn(shape, generator=generator) * .15).to(adapter_dtype))
            for shape in [(32, 5), (7, 32), (32, 5), (7, 32), (32, 7), (5, 32)]])
        self.rows_seen = []

    def project(self, x, weight, a, b):
        base = F.linear(x.to(weight.dtype), weight)
        branch = F.linear(F.linear(x.to(a.dtype), a), b) * .75
        return (base + branch).to(base.dtype)

    def forward(self, x):
        self.rows_seen.append(x.numel() // x.shape[-1])
        ga, gb, ua, ub, da, db = self.adapters
        gate = self.project(x, self.gate, ga, gb)
        up = self.project(x, self.up, ua, ub)
        return self.project(F.gelu(gate, approximate='tanh') * up, self.down, da, db)


def inputs(shape, mode, dtype=torch.float64):
    generator = torch.Generator().manual_seed(23)
    if mode == 'view':
        leaf = torch.randn((*shape[:-1], shape[-1] * 2), generator=generator,
                           dtype=dtype, requires_grad=True)
        return leaf, leaf[..., ::2]
    leaf = torch.randn(shape, generator=generator, dtype=dtype, requires_grad=mode != 'none')
    return leaf, leaf


def incoming_like(output, density):
    gradient = torch.randn(output.shape, generator=torch.Generator().manual_seed(31), dtype=output.dtype)
    if density != 'dense':
        gradient.zero_()
        if density == 'sparse':
            rows = gradient.reshape(-1, gradient.shape[-1])
            rows[1::3] = .4
    return gradient


@pytest.mark.parametrize('shape', [(7, 5), (2, 4, 5), (2, 3, 4, 5)])
@pytest.mark.parametrize('mode', ['leaf', 'view', 'none'])
@pytest.mark.parametrize('density', ['sparse', 'dense', 'zero'])
def test_full_forward_and_all_adapter_gradients_match_native(shape, mode, density):
    native = PointwiseLoRA()
    candidate = deepcopy(native)
    native_leaf, native_x = inputs(shape, mode)
    candidate_leaf, candidate_x = inputs(shape, mode)
    expected = native(native_x)
    stats = {}
    actual = apply_sparse_mlp(candidate.forward, candidate_x, candidate.adapters, stats)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    incoming = incoming_like(expected, density)
    expected.backward(incoming)
    actual.backward(incoming)
    if mode != 'none':
        torch.testing.assert_close(candidate_leaf.grad, native_leaf.grad, rtol=1e-11, atol=1e-13)
    else:
        assert candidate_leaf.grad is None
    for actual_parameter, expected_parameter in zip(candidate.adapters, native.adapters):
        assert actual_parameter.grad is not None
        torch.testing.assert_close(actual_parameter.grad, expected_parameter.grad, rtol=1e-11, atol=1e-13)
    active = int(incoming.reshape(-1, incoming.shape[-1]).ne(0).any(-1).sum())
    total = incoming.numel() // incoming.shape[-1]
    assert stats['total_rows'] == total
    assert stats['active_rows'] == active
    assert stats['skipped_rows'] == total - active
    assert candidate.rows_seen == [total] + ([active] if active else [])


def test_zero_gradients_still_apply_adamw_weight_decay():
    native = PointwiseLoRA()
    candidate = deepcopy(native)
    x = torch.randn(2, 4, 5, dtype=torch.float64)
    before = [p.detach().clone() for p in candidate.adapters]
    for model, sparse in [(native, False), (candidate, True)]:
        optimizer = torch.optim.AdamW(model.adapters, lr=.02, weight_decay=.1)
        output = apply_sparse_mlp(model.forward, x, model.adapters) if sparse else model(x)
        output.backward(torch.zeros_like(output))
        assert all(p.grad is not None and not p.grad.any() for p in model.adapters)
        optimizer.step()
    for old, actual, expected in zip(before, candidate.adapters, native.adapters):
        assert not torch.equal(old, actual)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize('reentrant', [False, True])
def test_checkpoint_and_residual_composition_preserve_gradients(reentrant):
    native = PointwiseLoRA()
    candidate = deepcopy(native)
    native_x = torch.randn(2, 4, 5, dtype=torch.float64, requires_grad=True)
    candidate_x = native_x.detach().clone().requires_grad_()
    expected = checkpoint(lambda x: native(x) + x, native_x, use_reentrant=reentrant)
    actual = checkpoint(lambda x: apply_sparse_mlp(candidate.forward, x, candidate.adapters) + x,
                        candidate_x, use_reentrant=reentrant)
    incoming = incoming_like(expected, 'sparse')
    expected.backward(incoming)
    actual.backward(incoming)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for a, b in zip([candidate_x, *candidate.adapters], [native_x, *native.adapters]):
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize('context', [torch.no_grad, torch.inference_mode])
def test_inference_calls_original_without_custom_autograd(context):
    model = PointwiseLoRA()
    x = torch.randn(2, 3, 5, dtype=torch.float64, requires_grad=True)
    stats = {}
    with context():
        expected = model(x)
        actual = apply_sparse_mlp(model.forward, x, model.adapters, stats)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.grad_fn is None and stats == {}


def test_exact_tiny_nonzero_gradient_is_not_pruned():
    model = PointwiseLoRA()
    x = torch.randn(3, 5, dtype=torch.float64)
    stats = {}
    output = apply_sparse_mlp(model.forward, x, model.adapters, stats)
    incoming = torch.zeros_like(output)
    incoming[1, 0] = 1e-100
    output.backward(incoming)
    assert stats['active_rows'] == 1
    assert any(p.grad.ne(0).any() for p in model.adapters)


def test_four_target_weighted_microbatches_accumulate_all_adapter_gradients():
    native = PointwiseLoRA()
    candidate = deepcopy(native)
    stats = {}
    targets = [2, 3, 4, 5]
    for length, count in zip([5, 6, 7, 8], targets):
        x = torch.randn(1, length, 5, dtype=torch.float64)
        expected = native(x)
        actual = apply_sparse_mlp(candidate.forward, x, candidate.adapters, stats)
        incoming = torch.zeros_like(expected)
        incoming[:, -count:] = count / sum(targets)
        expected.backward(incoming)
        actual.backward(incoming)
    for a, b in zip(candidate.adapters, native.adapters):
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-11, atol=1e-13)
    assert stats['backward_calls'] == 4
    assert stats['total_rows'] == 26
    assert stats['active_rows'] == sum(targets)


def test_mixed_bf16_base_fp32_adapters_keep_native_dtype_boundaries():
    native = PointwiseLoRA(mixed=True)
    candidate = deepcopy(native)
    native_x = torch.randn(2, 4, 5, dtype=torch.bfloat16, requires_grad=True)
    candidate_x = native_x.detach().clone().requires_grad_()
    try:
        expected = native(native_x)
    except RuntimeError as error:
        pytest.skip('CPU BF16 linear/GELU unavailable: ' + str(error))
    actual = apply_sparse_mlp(candidate.forward, candidate_x, candidate.adapters)
    assert actual.dtype == expected.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    incoming = incoming_like(expected, 'sparse')
    expected.backward(incoming)
    actual.backward(incoming)
    torch.testing.assert_close(candidate_x.grad, native_x.grad, rtol=.02, atol=2e-5)
    for a, b in zip(candidate.adapters, native.adapters):
        assert a.grad.dtype == b.grad.dtype == torch.float32
        torch.testing.assert_close(a.grad, b.grad, rtol=2e-5, atol=2e-7)
