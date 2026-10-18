"""Shape annotations preserve forward/VJP values and hold only scalar metadata."""
from contextlib import contextmanager
import importlib.util
from pathlib import Path

import torch

from benchmarks.training_perf.small_sft_shape_profile import ShapeScopes


def test_shapes_preserve_forward_and_backward(monkeypatch):
    labels = []

    @contextmanager
    def record(label):
        labels.append(label)
        yield

    monkeypatch.setattr(torch.profiler, 'record_function', record)
    generator = torch.Generator().manual_seed(219)
    x = torch.randn(7, 5, generator=generator, requires_grad=True)
    weight = torch.randn(5, 3, generator=generator, requires_grad=True)
    gradient = torch.randn(7, 3, generator=generator)
    expected = x @ weight * 2 + 1
    expected_grad = torch.autograd.grad(expected, (x, weight), gradient)
    scopes = ShapeScopes()
    with scopes:
        actual = x @ weight * 2 + 1
        actual_grad = torch.autograd.grad(actual, (x, weight), gradient)
        batch = torch.bmm(x.detach().unsqueeze(0), weight.detach().unsqueeze(0))
    assert torch.equal(actual, expected) and torch.equal(batch[0], x @ weight)
    assert all(torch.equal(a, b) for a, b in zip(actual_grad, expected_grad))
    assert 'OperandShape/mm/[7, 5]x[5, 3]' in labels
    assert 'OperandShape/mm/[7, 3]x[3, 5]' in labels
    assert 'OperandShape/mm/[5, 7]x[7, 3]' in labels
    assert 'OperandShape/bmm/[1, 7, 5]x[1, 5, 3]' in labels
    assert all(isinstance(k, str) and type(v) is int for k, v in scopes.counts.items())


def test_private_runner_composition(monkeypatch):
    here = Path(__file__).resolve().parent
    monkeypatch.syspath_prepend(str(here))
    path = here / 'small_sft_shape_profile_run.py'
    spec = importlib.util.spec_from_file_location('shape_profile_worker', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = (here / 'small_sft_forward_cache_run.py').read_text()
    changed = module.rewrite(source)
    assert '_shape_native=_shape_native' in changed
    assert "'../small_sft_sparse_score_selected.py'" in changed
    compile(changed, 'shape_profile_recipe', 'exec')


def test_selective_checkpoint_cache_keeps_producer_count():
    from functools import partial
    from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts

    generator = torch.Generator().manual_seed(220)
    x = torch.randn(7, 5, generator=generator, requires_grad=True)
    weight = torch.randn(5, 3, generator=generator, requires_grad=True)
    gradient = torch.randn(7, 3, generator=generator)
    function = lambda a, b: torch.nn.functional.gelu(a @ b)
    context = partial(create_selective_checkpoint_contexts, [torch.ops.aten.mm.default])
    expected = checkpoint(function, x, weight, use_reentrant=False, context_fn=context)
    expected_grad = torch.autograd.grad(expected, (x, weight), gradient)
    scopes = ShapeScopes()
    with scopes:
        actual = checkpoint(function, x, weight, use_reentrant=False, context_fn=context)
        actual_grad = torch.autograd.grad(actual, (x, weight), gradient)
    assert torch.equal(actual, expected)
    assert all(torch.equal(a, b) for a, b in zip(actual_grad, expected_grad))
    assert scopes.counts['OperandShape/mm/[7, 5]x[5, 3]'] == 1
