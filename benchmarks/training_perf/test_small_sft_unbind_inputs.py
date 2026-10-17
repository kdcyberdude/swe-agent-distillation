"""Exact disjoint input-gradient routing through decorated checkpointed layers."""
from functools import wraps
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from benchmarks.training_perf import small_sft_unbind_inputs as candidate


def decorated(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        return function(*args, **kwargs)
    return wrapper


class Model:
    def project_per_layer_inputs(self, inputs_embeds, per_layer_inputs):
        return per_layer_inputs * inputs_embeds

    @decorated
    def forward(self, inputs_embeds, per_layer_inputs):
        if per_layer_inputs is not None:
            per_layer_inputs = self.project_per_layer_inputs(inputs_embeds, per_layer_inputs)
        outputs = []
        for i in range(5):
            per_layer_input = per_layer_inputs[:, :, i, :] if per_layer_inputs is not None else None
            outputs.append(checkpoint(lambda x: x.square(), per_layer_input, use_reentrant=False))
        return tuple(outputs)


@pytest.mark.parametrize('active', [[0, 1, 2, 3, 4], [0, 3]])
def test_values_gradients_decorators_and_restore(active):
    torch.manual_seed(222)
    inputs = torch.randn(1, 7, 5, 3, dtype=torch.bfloat16)
    gradients = [torch.randn(1, 7, 3, dtype=torch.bfloat16) for _ in active]
    model = Model()
    original = Model.forward.__wrapped__.__code__
    decorated_forward = Model.forward
    results = []
    scale_values = torch.randn_like(inputs)
    for changed in (False, True):
        x = inputs.detach().requires_grad_()
        scale = scale_values.detach().clone().requires_grad_()
        if changed:
            with candidate.binding(SimpleNamespace(Gemma4TextModel=Model), enabled=True) as state:
                values = model.forward(scale, x)
                grads = torch.autograd.grad(tuple(values[i] for i in active), (x, scale), gradients)
                assert Model.forward is decorated_forward
            assert state['restored']
        else:
            values = model.forward(scale, x)
            grads = torch.autograd.grad(tuple(values[i] for i in active), (x, scale), gradients)
        results.append((values, grads))
    for group in (0, 1):
        assert all(torch.equal(a, b) for a, b in zip(results[0][group], results[1][group]))
    assert Model.forward.__wrapped__.__code__ is original


def test_pinned_actual_model_compiles_and_restores():
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    import inspect
    forward = gemma.Gemma4TextModel.forward
    original = inspect.unwrap(forward).__code__
    with candidate.binding(gemma, enabled=True) as state:
        assert gemma.Gemma4TextModel.forward is forward
        assert inspect.unwrap(forward).__code__ is not original
    assert state['restored'] and inspect.unwrap(forward).__code__ is original
    with pytest.raises(ValueError, match='Explicit'):
        with candidate.binding(gemma):
            pass
