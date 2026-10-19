"""Exact rowwise RMS VJP, full forward, checkpoint composition and ownership."""
from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint, CheckpointPolicy, create_selective_checkpoint_contexts

import small_sft_late_roots as roots
import small_sft_late_rms as candidate


class Norm(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(4, dtype=dtype), requires_grad=False)

    def forward(self, value):
        # Same row independence and represented boundary; CUDA uses the existing
        # installed RMS operation, not this CPU expression.
        x = value.double() if value.dtype == torch.float64 else value.float()
        return (x*(x.square().mean(-1, keepdim=True)+1e-6).rsqrt()*self.weight).to(value.dtype)


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float64])
def test_full_forward_and_all_input_gradients_exact_with_roots_and_sac(dtype):
    torch.manual_seed(710)
    modules = [Norm(dtype) for _ in range(2)]
    originals = [m.forward for m in modules]
    values = torch.randn(1, 7, 4, dtype=dtype)*.1
    state = dict(replay=False)
    stats = dict(full_forward=0, replay_forward=0, backwards=0)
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
            if op is torch.ops.aten.sin.default else CheckpointPolicy.PREFER_RECOMPUTE)
        return phase(False, fwd), phase(True, replay)
    def run(sparse):
        x = values.clone().requires_grad_()
        execute = partial(checkpoint, use_reentrant=False, context_fn=contexts)
        if sparse:
            execute = roots.wrap(torch, execute, dict(input_ids=[0]*7, loss_start=4),
                                 dict(bytes=0, peak_bytes=0, saved=0, reused=0))
            for module, original in zip(modules, originals):
                module.forward = candidate.forward(torch, module, original, state, (7, 3, 6), stats)
        def block(h):
            for module in modules:
                h = h+torch.sin(module(h))*.1
            return h
        output = execute(block, x)
        loss = output[:, 3:6].square().sum()
        loss.backward()
        for module, original in zip(modules, originals):
            module.forward = original
        return output, loss, x.grad
    native, sparse = run(False), run(True)
    assert all(torch.equal(a, b) for a, b in zip(native, sparse))
    assert stats == dict(full_forward=2, replay_forward=2, backwards=2)


def test_input_and_frozen_weight_mutation_guards():
    module = Norm(torch.float64)
    state = dict(replay=False)
    for mutated in ['input', 'weight']:
        values = torch.randn(1, 7, 4, dtype=torch.float64, requires_grad=True)
        execute = candidate.forward(torch, module, module.forward, state, (7, 3, 6),
                                    dict(full_forward=0, replay_forward=0, backwards=0))
        output = execute(values)
        with torch.no_grad():
            (values if mutated == 'input' else module.weight).add_(1)
        with pytest.raises((AssertionError, RuntimeError), match='mutated|modified by an inplace operation'):
            output[:, 3:6].sum().backward()


def test_one_hundred_module_installation_restores_after_failure():
    class Text:
        def gradient_checkpointing_enable(self):
            self.called = True
    text = Text()
    text.config = SimpleNamespace(num_kv_shared_layers=20)
    text.layers = [SimpleNamespace(self_attn=SimpleNamespace(is_kv_shared_layer=i >= 15),
        enable_moe_block=False, **{name: Norm(torch.float64) for name in candidate.ROLES}) for i in range(35)]
    owner = Text.gradient_checkpointing_enable
    with pytest.raises(RuntimeError, match='partial'):
        with candidate.install(torch, SimpleNamespace(Gemma4TextModel=Text, Gemma4RMSNorm=Norm),
                               dict(replay=False), dict(input_ids=[0]*7, loss_start=4)) as stats:
            text.gradient_checkpointing_enable()
            assert text.called and stats['selected_modules'] == 100
            assert all('forward' not in getattr(layer, name).__dict__ for layer in text.layers[:15] for name in candidate.ROLES)
            raise RuntimeError('partial')
    assert stats['restored'] and Text.gradient_checkpointing_enable is owner
    assert all('forward' not in getattr(layer, name).__dict__ for layer in text.layers for name in candidate.ROLES)
    assert not torch.cuda.is_initialized()
