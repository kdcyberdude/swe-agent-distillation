"""Frozen projector replay must retain native full products and SAC semantics."""
from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint, CheckpointPolicy, create_selective_checkpoint_contexts

import small_sft_late_roots as roots
import small_sft_projection_cache as candidate


@pytest.mark.parametrize('layer_index', [0, 15])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float64])
def test_native_full_gradients_and_projection_product_counts(layer_index, dtype):
    torch.manual_seed(827)
    q = torch.nn.Linear(4, 8, bias=False, dtype=dtype).requires_grad_(False)
    o = torch.nn.Linear(8, 4, bias=False, dtype=dtype).requires_grad_(False)
    original_q, original_o = q.forward, o.forward
    values = [torch.randn(1, 7, width, dtype=dtype)*.1 for width in (4, 8, 8)]
    initial_a = torch.randn(4, 2, dtype=dtype)*.1
    initial_b = torch.randn(2, 8, dtype=dtype)*.1
    state = dict(replay=False)
    cache = candidate.Cache(torch, {q: layer_index, o: layer_index}, dict(input_ids=[0]*7, loss_start=4))
    rows = 7 if layer_index < 15 else 3
    cache.stats['planned_peak_bytes'] = rows*12*torch.empty((), dtype=dtype).element_size()

    class Products(TorchDispatchMode):
        def __init__(self):
            self.calls = []

        def __torch_dispatch__(self, op, types, args=(), kwargs=None):
            result = op(*args, **(kwargs or {}))
            if op is torch.ops.aten.mm.default:
                for name, module in (('q', q), ('o', o)):
                    if args[1].untyped_storage().data_ptr() == module.weight.untyped_storage().data_ptr():
                        direction = 'forward' if args[1].shape == module.weight.T.shape else 'backward'
                        self.calls.append((name, direction, tuple(args[0].shape)))
            return result

    @contextmanager
    def phase(replay, mode):
        previous = state['replay']
        state['replay'] = replay
        try:
            with mode:
                yield
        finally:
            state['replay'] = previous

    def contexts():
        fwd, replay = create_selective_checkpoint_contexts(
            lambda ctx, op, *args, **kwargs: CheckpointPolicy.MUST_SAVE
            if op is torch.ops.aten._softmax.default else CheckpointPolicy.PREFER_RECOMPUTE)
        return phase(False, fwd), phase(True, replay)

    def run(cached):
        x, k, v = [value.clone().requires_grad_() for value in values]
        a, b = initial_a.clone().requires_grad_(), initial_b.clone().requires_grad_()

        def block(h):
            query = q(h) + (h@a)@b
            scores = query@k.transpose(-1, -2)
            probability = scores.softmax(-1)
            h = h+o(probability@v)
            return h+torch.sin(h)*.1

        execute = partial(checkpoint, use_reentrant=False, context_fn=contexts)
        if cached:
            q.forward = candidate.forward(torch, q, original_q, state, cache)
            o.forward = candidate.forward(torch, o, original_o, state, cache)
            if layer_index >= 15:
                execute = roots.wrap(torch, execute, dict(input_ids=[0]*7, loss_start=4),
                                     dict(bytes=0, peak_bytes=0, saved=0, reused=0))
        products = Products()
        with products:
            output = execute(block, x)
            loss = output[:, 3:6].square().sum()
            loss.backward()
        q.forward, o.forward = original_q, original_o
        return [output, loss, x.grad, k.grad, v.grad, a.grad, b.grad], products.calls

    native, native_products = run(False)
    cached, cached_products = run(True)
    assert all(torch.equal(a, b) for a, b in zip(native, cached))
    for name, width in (('q', 8), ('o', 4)):
        assert sum(n == name and d == 'forward' for n, d, _ in native_products) == 2
        assert sum(n == name and d == 'forward' for n, d, _ in cached_products) == 1
        assert [(n, d, shape) for n, d, shape in cached_products if n == name and d == 'backward'] == [(name, 'backward', (7, width))]
    assert not cache.values and cache.stats['bytes'] == 0
    assert cache.stats['saved'] == cache.stats['reused'] == cache.stats['backwards'] == 2
    assert cache.stats['peak_bytes'] == cache.stats['planned_peak_bytes']


def test_full_payload_and_frozen_weight_mutation_guards():
    module = torch.nn.Linear(4, 8, bias=False).requires_grad_(False)
    cache = candidate.Cache(torch, {module: 0}, dict(input_ids=[0]*7, loss_start=4))
    cache.stats['planned_peak_bytes'] = 7*8*4
    state = dict(replay=False)
    execute = candidate.forward(torch, module, module.forward, state, cache)
    x = torch.randn(1, 7, 4, requires_grad=True)
    output = execute(x)
    cache.values[module][0].add_(1)
    with pytest.raises(AssertionError, match='payload mutated'):
        cache.take(module)
    # A separate invocation proves standard autograd's frozen-weight version check.
    cache = candidate.Cache(torch, {module: 0}, dict(input_ids=[0]*7, loss_start=4))
    cache.stats['planned_peak_bytes'] = 7*8*4
    execute = candidate.forward(torch, module, module.forward, state, cache)
    output = execute(x)
    module.weight.add_(1)
    with pytest.raises(RuntimeError, match='modified by an inplace operation'):
        output.sum().backward()


def test_model_hook_restores_module_methods_and_existing_checkpoint_owner():
    class Text:
        def gradient_checkpointing_enable(self):
            self.called = True

    text = Text()
    text.layers = []
    for i in range(35):
        modules = {name: torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16).requires_grad_(False)
                   for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj')}
        text.layers.append(SimpleNamespace(self_attn=SimpleNamespace(**modules, is_kv_shared_layer=i >= 15)))
    original = Text.gradient_checkpointing_enable
    with pytest.raises(RuntimeError, match='partial'):
        with candidate.install(torch, SimpleNamespace(Gemma4TextModel=Text), dict(replay=False),
                               dict(input_ids=[0]*7, loss_start=4)) as cache:
            text.gradient_checkpointing_enable()
            assert text.called and cache.stats['selected_modules'] == 100
            assert all('forward' in layer.self_attn.q_proj.__dict__ for layer in text.layers)
            raise RuntimeError('partial')
    assert cache.stats['restored'] and Text.gradient_checkpointing_enable is original
    assert all('forward' not in getattr(layer.self_attn, name).__dict__
               for layer in text.layers for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'))
