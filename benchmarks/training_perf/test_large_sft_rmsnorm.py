import inspect
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_rmsnorm as rms
from benchmarks.training_perf import large_sft_rmsnorm_probe as probe


@pytest.mark.parametrize('dimension', [256, 512, 5376])
@pytest.mark.parametrize('weighted', [False, True])
def test_derivative_reference_preserves_weighted_BF16_gradient_boundary(dimension, weighted):
    torch.manual_seed(33)
    inputs = torch.randn(1, 17, dimension, dtype=torch.bfloat16)
    incoming = torch.randn_like(inputs)
    weight = torch.randn(dimension, dtype=inputs.dtype) if weighted else None
    native = probe.native_vjp(torch, inputs, weight, incoming)
    reference = probe.oracle(torch, inputs, weight, incoming)
    assert probe.metric(torch, native, reference)['relative_L2'] < .005
    if weighted:
        # A float weighting shortcut removes a real rounding boundary.
        unrounded = probe.oracle(torch, inputs, None, incoming.float() * weight.float())
        assert not torch.equal(unrounded.to(inputs.dtype), native)


def test_fresh_function_reuses_native_forward_and_clears_cache_before_fused_backward(monkeypatch):
    events = []
    original = SimpleNamespace(__name__='qat_actor_eager_native_norm_forward_v2',
                               clear_native_marlin_gpu_cache=lambda: events.append('clear'))
    result, inputs, incoming = object(), object(), object()
    monkeypatch.setattr(rms, 'vjp', lambda torch, x, w, g: (events.append((x, w, g)), result)[1])
    forward = rms.create(torch, original, enabled=True)
    function = inspect.getclosurevars(forward).nonlocals['RetiredChunks']
    ctx = SimpleNamespace(needs_input_grad=(True, False, False, False),
                          has_weight=False, saved_tensors=(inputs,))
    assert function.forward.__code__.co_filename.endswith('norm-retirement-v1.py')
    with torch.no_grad():
        assert function.backward(ctx, incoming) == (result, None, None, None)
    assert events == ['clear', (inputs, None, incoming)]


def test_frozen_first_order_contract_and_default_off():
    original = SimpleNamespace(__name__='qat_actor_eager_native_norm_forward_v2')
    with pytest.raises(ValueError, match='Explicit'):
        rms.create(torch, original)
    fn = rms.create(torch, original, enabled=True)
    function = inspect.getclosurevars(fn).nonlocals['RetiredChunks']
    with pytest.raises(ValueError, match='First-order'):
        function.backward(SimpleNamespace(needs_input_grad=(True, True)), None)
