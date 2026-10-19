import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.checkpoint import checkpoint

from benchmarks.training_perf import large_sft_tail_checkpoint as tail


def test_grouped_guard_admits_only_original_or_exact_saved_tail_pattern():
    before = tail.GUARD_BEFORE
    after = tail.GUARD_AFTER
    assert 'num_kv_shared_layers' not in after and 'use_cache' not in after
    for selected, expected in [(set(), True), (set(range(3, 60, 4)), True), ({2, 3}, False), ({3}, False)]:
        model = SimpleNamespace(layers=[SimpleNamespace(gradient_checkpointing=i not in selected) for i in range(60)])
        assert not eval(after, {'self': model}) is expected


def test_saved_tail_preserves_group_visitation_and_restores_flags():
    path = Path(__file__).parent / 'research/sft31-32k-context-resume-20261011-grouped-owner-cursor-v1.py'
    spec = importlib.util.spec_from_file_location('tail_cursor', path)
    cursor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cursor)
    backend = SimpleNamespace(drain=lambda: None, check_input=lambda r: None,
        gather=lambda r: None, make_ready=lambda r: None, check_peak=lambda: None,
        select=lambda *a: None, lease=lambda *a: None, end_lease=lambda *a: None,
        clear_prepared=lambda: None, retire=lambda r: None, validate=lambda r: None,
        retain_after_failure=lambda error: None)
    weights = cursor.GroupWeights(backend, lambda *a: None, groups=(56,), enabled=True)
    layers = [SimpleNamespace(gradient_checkpointing=True) for _ in range(60)]
    policy = SimpleNamespace(text_model=SimpleNamespace(layers=layers))
    with tail.binding(policy, weights, enabled=True) as stats:
        assert [i for i, layer in enumerate(layers) if not layer.gradient_checkpointing] == list(range(3, 60, 4))
        weights.begin('forward', 56)
        for i in range(56, 60):
            weights.enter_layer(i)
        weights.retire()
        weights.begin('backward', 56)
        with weights.recompute():
            for i in range(56, 60):
                weights.enter_layer(i)
        assert weights.cursor.layers == [59]
        with weights.vjp(59):
            pass
        for i in (58, 57, 56):
            weights.enter_layer(i)
            with weights.vjp(i):
                pass
        weights.backward_complete()
        weights.retire()
    assert stats['saved_tail_entries'] == 1 and stats['restored']
    assert all(layer.gradient_checkpointing for layer in layers)


def test_saved_tail_keeps_toy_bf16_forward_and_parameter_gradients_exact():
    torch.manual_seed(21)
    matrices = [torch.randn(16, 16, dtype=torch.bfloat16).requires_grad_() for _ in range(4)]
    inputs = torch.randn(1, 13, 16, dtype=torch.bfloat16)
    incoming = torch.randn_like(inputs)
    results = []
    for saved_tail in (False, True):
        x = inputs.detach().requires_grad_()
        y = x
        for index, matrix in enumerate(matrices):
            def layer(value, weight=matrix):
                return value + (value @ weight).tanh()
            y = layer(y) if saved_tail and index == 3 else checkpoint(layer, y, use_reentrant=False)
        gradients = torch.autograd.grad(y, (x, *matrices), incoming)
        results.append((y.detach(), gradients))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    for a, b in zip(results[0][1], results[1][1]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
