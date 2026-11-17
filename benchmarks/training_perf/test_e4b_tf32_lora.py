from pathlib import Path
import sys

import pytest

torch = pytest.importorskip('torch')
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e4b_tf32_lora import apply_tf32_linear


def represented_inputs(shape, view, x_grad, weight_grad, dtype=torch.float32):
    generator = torch.Generator().manual_seed(47)
    x_shape = (*shape[:-1], shape[-1] * (2 if view else 1))
    w_shape = (7, 5 * (2 if view else 1))
    x = (torch.randn(x_shape, generator=generator) * .2).to(dtype).requires_grad_(x_grad)
    weight = (torch.randn(w_shape, generator=generator) * .2).to(dtype).requires_grad_(weight_grad)
    return x, weight, x[..., ::2] if view else x, weight[..., ::2] if view else weight


@pytest.mark.parametrize('shape', [(5,), (7, 5), (2, 4, 5), (2, 3, 4, 5)])
@pytest.mark.parametrize('view', [False, True])
@pytest.mark.parametrize('requires', [(True, True), (False, True), (True, False)])
@pytest.mark.parametrize('zero', [False, True])
def test_native_and_represented_fp64_forward_and_gradients(shape, view, requires, zero):
    candidate = represented_inputs(shape, view, *requires)
    native = represented_inputs(shape, view, *requires)
    oracle = represented_inputs(shape, view, *requires, dtype=torch.float64)
    actual = apply_tf32_linear(*candidate[2:])
    expected = F.linear(*native[2:])
    reference = F.linear(*oracle[2:])
    incoming = torch.randn((*actual.shape[:-1], actual.shape[-1] * 2),
                           generator=torch.Generator().manual_seed(53))[..., ::2]
    if zero:
        incoming.zero_()
    actual.backward(incoming)
    expected.backward(incoming)
    reference.backward(incoming.double())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual.double(), reference, rtol=2e-6, atol=2e-7)
    for actual_leaf, native_leaf, oracle_leaf, required in zip(candidate, native, oracle, requires):
        if not required:
            assert actual_leaf.grad is None
            continue
        assert actual_leaf.grad is not None
        torch.testing.assert_close(actual_leaf.grad, native_leaf.grad, rtol=2e-6, atol=2e-7)
        torch.testing.assert_close(actual_leaf.grad.double(), oracle_leaf.grad, rtol=2e-6, atol=2e-7)
        if zero:
            assert not actual_leaf.grad.any()


@pytest.mark.parametrize('shape', [(0, 5), (2, 0, 5)])
def test_empty_rows_return_real_zero_weight_gradients(shape):
    x = torch.empty(shape, requires_grad=True)
    weight = torch.ones(7, 5, requires_grad=True)
    apply_tf32_linear(x, weight).sum().backward()
    assert x.grad.shape == x.shape
    assert weight.grad is not None and not weight.grad.any()


def test_accumulation_through_two_nonzero_lora_factors_matches_fp64():
    generator = torch.Generator().manual_seed(59)
    factors = [torch.randn(3, 5, generator=generator) * .2,
               torch.randn(7, 3, generator=generator) * .2]
    native = [p.clone().requires_grad_() for p in factors]
    candidate = [p.clone().requires_grad_() for p in factors]
    oracle = [p.double().requires_grad_() for p in factors]
    for index, scale in enumerate([.1, .3, .2, .4]):
        represented = torch.randn(2, index + 1, 5, generator=generator) * .2
        incoming = torch.randn(2, index + 1, 7, generator=generator) * scale
        for parameters, function, dtype in [(native, F.linear, torch.float32),
                                             (candidate, apply_tf32_linear, torch.float32),
                                             (oracle, F.linear, torch.float64)]:
            x = represented.to(dtype)
            result = function(torch.tanh(function(x, parameters[0])), parameters[1])
            result.backward(incoming.to(dtype))
    for actual, expected, reference in zip(candidate, native, oracle):
        torch.testing.assert_close(actual.grad, expected.grad, rtol=3e-6, atol=3e-7)
        torch.testing.assert_close(actual.grad.double(), reference.grad, rtol=3e-6, atol=3e-7)


@pytest.mark.parametrize('reentrant', [False, True])
def test_checkpoint_composition_preserves_cpu_gradients(reentrant):
    x, weight, _, _ = represented_inputs((2, 4, 5), False, True, True)
    native_x = x.detach().clone().requires_grad_()
    native_weight = weight.detach().clone().requires_grad_()
    stats = {}
    actual = checkpoint(lambda value: torch.tanh(apply_tf32_linear(value, weight, stats)),
                        x, use_reentrant=reentrant)
    expected = checkpoint(lambda value: torch.tanh(F.linear(value, native_weight)),
                          native_x, use_reentrant=reentrant)
    incoming = torch.randn(actual.shape, generator=torch.Generator().manual_seed(61))
    actual.backward(incoming)
    expected.backward(incoming)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, native_x.grad, rtol=2e-6, atol=2e-7)
    torch.testing.assert_close(weight.grad, native_weight.grad, rtol=2e-6, atol=2e-7)
    assert stats['backward_calls'] == 1


@pytest.mark.parametrize('initial', ['highest', 'high', 'medium'])
def test_high_scope_and_stats_restore_precision(initial, monkeypatch):
    previous = torch.get_float32_matmul_precision()
    observations = []
    linear, matmul = F.linear, torch.matmul

    def observed(function):
        def call(*args, **kwargs):
            observations.append(torch.get_float32_matmul_precision())
            return function(*args, **kwargs)
        return call

    monkeypatch.setattr(F, 'linear', observed(linear))
    monkeypatch.setattr(torch, 'matmul', observed(matmul))
    try:
        torch.set_float32_matmul_precision(initial)
        x, weight, _, _ = represented_inputs((2, 3, 5), False, True, True)
        stats = {}
        output = apply_tf32_linear(x, weight, stats)
        assert torch.get_float32_matmul_precision() == initial
        output.sum().backward()
        assert torch.get_float32_matmul_precision() == initial
        assert observations == ['high', 'high', 'high']
        assert stats == dict(forward_calls=1, backward_calls=1,
                             last_precision='high', last_allow_tf32=True)
    finally:
        torch.set_float32_matmul_precision(previous)


@pytest.mark.parametrize('context', [torch.no_grad, torch.inference_mode])
def test_no_grad_and_inference_use_native_precision(context, monkeypatch):
    previous = torch.get_float32_matmul_precision()
    seen = []
    native = F.linear

    def observed(*args):
        seen.append(torch.get_float32_matmul_precision())
        return native(*args)

    monkeypatch.setattr(F, 'linear', observed)
    try:
        torch.set_float32_matmul_precision('highest')
        x, weight, _, _ = represented_inputs((2, 5), False, True, True)
        stats = {}
        with context():
            actual = apply_tf32_linear(x, weight, stats)
        torch.testing.assert_close(actual, native(x, weight), rtol=0, atol=0)
        assert not actual.requires_grad
        assert seen == ['highest'] and stats == {}
    finally:
        torch.set_float32_matmul_precision(previous)


class ReplayStop(BaseException):
    pass


@pytest.mark.parametrize('stage', ['forward', 'backward'])
@pytest.mark.parametrize('exception', [RuntimeError, ReplayStop])
def test_precision_restores_when_an_operation_raises(stage, exception, monkeypatch):
    previous = torch.get_float32_matmul_precision()

    def failure(*args):
        assert torch.get_float32_matmul_precision() == 'high'
        raise exception('injected linear failure')

    try:
        torch.set_float32_matmul_precision('highest')
        x, weight, _, _ = represented_inputs((2, 5), False, True, True)
        if stage == 'forward':
            monkeypatch.setattr(F, 'linear', failure)
            operation = lambda: apply_tf32_linear(x, weight)
        else:
            result = apply_tf32_linear(x, weight)
            monkeypatch.setattr(torch, 'matmul', failure)
            operation = lambda: result.sum().backward()
        with pytest.raises(exception, match='injected linear failure'):
            operation()
        assert torch.get_float32_matmul_precision() == 'highest'
    finally:
        torch.set_float32_matmul_precision(previous)


def test_only_first_derivatives_are_supported():
    x, weight, _, _ = represented_inputs((2, 5), False, True, True)
    gradient, = torch.autograd.grad(apply_tf32_linear(x, weight).sum(), x, create_graph=True)
    with pytest.raises(RuntimeError, match='does not require grad|once_differentiable'):
        torch.autograd.grad(gradient.sum(), weight)


@pytest.mark.parametrize('x_dtype,weight_dtype', [(torch.float64, torch.float32),
                                                (torch.float32, torch.float64),
                                                (torch.bfloat16, torch.bfloat16)])
def test_non_fp32_operands_are_rejected(x_dtype, weight_dtype):
    with pytest.raises(ValueError, match='float32'):
        apply_tf32_linear(torch.ones(2, 5, dtype=x_dtype), torch.ones(7, 5, dtype=weight_dtype))


def test_active_cpu_autocast_is_rejected_before_candidate_work():
    stats = {}
    with torch.autocast('cpu', dtype=torch.bfloat16):
        with pytest.raises(ValueError, match='autocast'):
            apply_tf32_linear(torch.ones(2, 5), torch.ones(7, 5, requires_grad=True), stats)
    assert stats == {}


def test_active_backward_cpu_autocast_is_rejected_before_gemm():
    stats = {}
    x, weight, _, _ = represented_inputs((2, 5), False, True, True)
    result = apply_tf32_linear(x, weight, stats)
    previous = torch.get_float32_matmul_precision()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        with pytest.raises(ValueError, match='autocast'):
            result.sum().backward()
    assert stats.get('backward_calls', 0) == 0
    assert torch.get_float32_matmul_precision() == previous


def test_nonreentrant_saved_tensor_replay_stays_outside_high_scope():
    previous = torch.get_float32_matmul_precision()
    seen = []
    try:
        torch.set_float32_matmul_precision('highest')
        x, weight, _, _ = represented_inputs((2, 5), False, True, True)

        def body(value):
            seen.append(torch.get_float32_matmul_precision())
            native = torch.sin(value)
            return apply_tf32_linear(native, weight).tanh()

        checkpoint(body, x, use_reentrant=False).sum().backward()
        assert len(seen) >= 2
        assert set(seen) == {'highest'}
        assert torch.get_float32_matmul_precision() == 'highest'
    finally:
        torch.set_float32_matmul_precision(previous)


def test_frozen_inputs_do_not_create_a_graph():
    x, weight, _, _ = represented_inputs((2, 5), False, False, False)
    result = apply_tf32_linear(x, weight)
    assert not result.requires_grad
    torch.testing.assert_close(result, F.linear(x, weight), rtol=0, atol=0)
