"""This Torch saver, root lifetime, and cached-global adjoint support semantics."""
from contextlib import contextmanager, nullcontext
from functools import partial
import gc
from types import SimpleNamespace
import weakref

import pytest
import torch
from torch.utils.checkpoint import checkpoint

import small_sft_late_roots as candidate


def stats():
    return dict(bytes=0, peak_bytes=0, saved=0, reused=0)


def test_checkpoint_hooks_release_full_root_and_keep_supported_gradients():
    values = torch.randn(1, 7, 4, dtype=torch.float64)
    baseline = values.clone().requires_grad_()
    torch.sin(baseline+.2)[:, 3:6].sum().backward()
    x = values.clone().requires_grad_()
    root = x+.2
    reference = weakref.ref(root)
    metadata = stats()
    run = candidate.wrap(torch, partial(checkpoint, use_reentrant=False),
                         dict(input_ids=[0]*7, loss_start=4), metadata)
    output = run(torch.sin, root)
    del root
    gc.collect()
    assert reference() is None
    assert metadata['bytes'] == 3*4*8
    output[:, 3:6].sum().backward()
    assert torch.equal(x.grad, baseline.grad)
    assert metadata['bytes'] == 0 and metadata['saved'] == metadata['reused'] == 1


def test_source_and_payload_mutation_still_fail():
    value = torch.randn(1, 7, 4)
    native = candidate.Saved(value)
    value.add_(1)
    with pytest.raises(AssertionError, match='input mutated'):
        native.restore(torch)
    packed = candidate.Saved(value, bounds=(3, 6), stats=stats())
    packed.value.add_(1)
    with pytest.raises(AssertionError, match='payload mutated'):
        packed.restore(torch)


def test_full_cached_global_vjps_keep_native_gradients_with_sparse_roots():
    torch.manual_seed(952)
    inputs = [torch.randn(1, 7, 4, dtype=torch.float64)*.2 for _ in range(3)]
    weights = [torch.randn(4, 4, dtype=torch.float64)*.1 for _ in range(2)]
    cache = {}
    replay = False

    class Attention(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v, index):
            if replay:
                y, lse = cache.pop(index)
            else:
                scores = q@k.transpose(-1, -2)
                lse = scores.logsumexp(-1, keepdim=True)
                y = torch.exp(scores-lse)@v
                cache[index] = (y.detach(), lse.detach())
            ctx.save_for_backward(q, k, v, y, lse)
            return y

        @staticmethod
        def backward(ctx, incoming):
            q, k, v, y, lse = ctx.saved_tensors
            # Same existing sparse-score rule: all four VJP products remain full.
            probability = torch.exp(q@k.transpose(-1, -2)-lse)
            probability = torch.where(incoming.ne(0).any(-1, keepdim=True), probability, 0.)
            dp = incoming@v.transpose(-1, -2)
            ds = probability*(dp-(incoming*y).sum(-1, keepdim=True))
            return ds@k, ds.transpose(-1, -2)@q, probability.transpose(-1, -2)@incoming, None

    @contextmanager
    def replay_context():
        nonlocal replay
        replay = True
        try:
            yield
        finally:
            replay = False

    def run(packed):
        metadata = stats()
        x, k, v = [value.clone().requires_grad_() for value in inputs]
        parameters = [value.clone().requires_grad_() for value in weights]
        h = x
        native = partial(checkpoint, use_reentrant=False,
                         context_fn=lambda: (nullcontext(), replay_context()))
        execute = candidate.wrap(torch, native, dict(input_ids=[0]*7, loss_start=4), metadata) if packed else native
        for index, parameter in enumerate(parameters):
            def layer(value, keys, values, index=index, parameter=parameter):
                q = torch.tanh(value@parameter)
                value = value + Attention.apply(q, keys, values, index)
                return value + torch.sin(value)*.1
            h = execute(layer, h, k, v)
        loss = h[:, 3:6].square().sum()
        loss.backward()
        assert not cache
        if packed:
            assert metadata['bytes'] == 0 and metadata['saved'] == metadata['reused'] == 2
        return [h, loss, x.grad, k.grad, v.grad]+[p.grad for p in parameters]

    assert all(torch.equal(a, b) for a, b in zip(run(False), run(True)))


def test_install_runs_after_existing_contexts_and_restores():
    checkpoint_call = partial(checkpoint, use_reentrant=False)

    class Text:
        def gradient_checkpointing_enable(self):
            for layer in self.layers:
                layer.gradient_checkpointing = True
                layer._gradient_checkpointing_func = checkpoint_call

    text = Text()
    text.config = SimpleNamespace(num_kv_shared_layers=20)
    text.layers = [SimpleNamespace(self_attn=SimpleNamespace(is_kv_shared_layer=i >= 15)) for i in range(35)]
    original = Text.gradient_checkpointing_enable
    with pytest.raises(RuntimeError, match='partial'):
        with candidate.binding(torch, SimpleNamespace(Gemma4TextModel=Text),
                               example=dict(input_ids=[0]*7, loss_start=4)) as metadata:
            text.gradient_checkpointing_enable()
            assert metadata['layers'] == list(range(15, 35))
            assert all(layer._gradient_checkpointing_func is checkpoint_call for layer in text.layers[:15])
            assert all(layer._gradient_checkpointing_func.__wrapped__ is checkpoint_call for layer in text.layers[15:])
            raise RuntimeError('partial')
    assert metadata['restored'] and Text.gradient_checkpointing_enable is original
    assert all(layer._gradient_checkpointing_func is checkpoint_call for layer in text.layers)
