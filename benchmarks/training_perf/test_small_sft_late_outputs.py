"""Replay payload lifetime, full-shape restoration, and checkpoint gradient identity."""
from contextlib import contextmanager, nullcontext
from pathlib import Path
import weakref

import pytest
import torch
from torch.utils.checkpoint import checkpoint, CheckpointPolicy, create_selective_checkpoint_contexts

import small_sft_late_outputs_cache as candidate
import small_sft_late_outputs_run as worker


def test_selected_rows_own_storage_and_reconstruct_original_shape():
    module = object()
    cache = candidate.Outputs(torch, {module: 15}, dict(input_ids=[0]*7, loss_start=4))
    value = torch.randn(1, 7, 4, dtype=torch.bfloat16)
    expected = value[:, 3:6].clone()
    reference = weakref.ref(value)
    cache[module] = value
    del value
    assert reference() is None
    assert cache.stats['bytes'] == expected.numel()*expected.element_size()
    restored = cache.pop(module)
    assert restored.shape == (1, 7, 4) and restored.is_contiguous()
    assert torch.equal(restored[:, 3:6], expected)
    assert restored[:, :3].count_nonzero() == restored[:, 6:].count_nonzero() == 0
    assert not cache and cache.stats['bytes'] == cache.stats['logical_bytes'] == 0
    assert cache.stats['saved'] == cache.stats['reused'] == 1


def test_early_outputs_stay_native_and_payload_mutation_rejected():
    early, late = object(), object()
    cache = candidate.Outputs(torch, {early: 14, late: 34}, dict(input_ids=[0]*7, loss_start=4))
    value = torch.randn(1, 7, 4)
    cache[early] = value
    assert cache.pop(early) is value
    cache[late] = value
    cache[late][0].add_(1)
    with pytest.raises(AssertionError, match='mutated'):
        cache.pop(late)


@pytest.mark.parametrize('selective', [False, True])
def test_checkpointed_replay_keeps_all_native_loss_and_gradients(selective):
    torch.manual_seed(934)
    module = object()
    cache = candidate.Outputs(torch, {module: 15}, dict(input_ids=[0]*7, loss_start=4))
    values = [torch.randn(1, 7, 4, dtype=torch.float64) for _ in range(3)]
    w1, w2 = [torch.randn(4, 4, dtype=torch.float64)*.1 for _ in range(2)]
    replay = False

    def mlp(x):
        return torch.tanh(x@w1)@w2

    class Frozen(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            if replay:
                return cache.pop(module)
            result = mlp(x)
            cache[module] = result.detach()
            return result

        @staticmethod
        def backward(ctx, incoming):
            x, = ctx.saved_tensors
            with torch.enable_grad():
                local = x.detach().requires_grad_()
                return torch.autograd.grad(mlp(local), local, incoming)[0]

    @contextmanager
    def replay_context():
        nonlocal replay
        replay = True
        try:
            yield
        finally:
            replay = False

    def run(sparse):
        x, k, v = [value.clone().requires_grad_() for value in values]
        q = torch.randn(4, 4, dtype=torch.float64, requires_grad=True)
        torch.nn.init.constant_(q, .13)

        def layer(h):
            h = h + torch.softmax((h@q)@k.transpose(-1, -2), -1)@v
            out = Frozen.apply(h) if sparse else mlp(h)
            h = h + out*(out.square().mean(-1, keepdim=True)+1e-6).rsqrt()
            return h + torch.sin(h)*.1

        @contextmanager
        def selective_replay(mode):
            with mode, replay_context():
                yield

        def contexts():
            if selective:
                forward, replay_mode = create_selective_checkpoint_contexts(lambda *args, **kwargs: CheckpointPolicy.PREFER_RECOMPUTE)
                return forward, selective_replay(replay_mode) if sparse else replay_mode
            return nullcontext(), replay_context() if sparse else nullcontext()
        output = checkpoint(layer, x, use_reentrant=False, context_fn=contexts)
        loss = output[:, 3:6].square().sum()
        loss.backward()
        return output, loss, x.grad, k.grad, v.grad, q.grad

    native, sparse = run(False), run(True)
    assert all(torch.equal(a, b) for a, b in zip(native, sparse))
    assert cache.stats['saved'] == cache.stats['reused'] == 1 and not cache


def test_private_composition_preserves_current_binding_and_worker():
    marker = object()
    original = candidate.current.binding.__wrapped__
    private = candidate.parent_binding(marker).__wrapped__
    assert private.__code__ is original.__code__
    assert private.__globals__['build']() is marker
    assert candidate.current.binding.__wrapped__ is original
    source = Path(worker.__file__).with_name('small_sft_forward_cache_run.py').read_text()
    changed = worker.rewrite(source)
    compile(changed, 'late-outputs-worker', 'exec')
    assert changed.count("'../small_sft_late_outputs_cache.py'") == 1
    assert 'observe=False' in changed and 'small_sft_compressed_mlp_scratch_binding as compressed' in changed
