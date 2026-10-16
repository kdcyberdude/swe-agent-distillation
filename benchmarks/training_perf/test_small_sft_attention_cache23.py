"""CPU structural checks with the real selected ATen op and a CPU test kernel.

This validates checkpoint/autograd composition, not the CUDA attention formula.
"""
from collections import Counter
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from small_sft_attention_cache23 import binding


def test_global_only_cache_preserves_gradients_replay_and_shared_kv(cpu_attention):
    calls, current = cpu_attention
    Text, gemma = model_classes(current)
    torch.manual_seed(407)
    inputs = torch.randn(1, 4, 8, 256)
    results = []
    for selected in (False, True):
        calls.clear()
        model, shared = Text(), {}
        hidden = inputs.clone().requires_grad_()
        context = binding(torch, gemma, enabled=True, local_layer_count=0) if selected else nullcontext(None)
        with context as metadata:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            output = model(hidden, shared)
            output.square().sum().backward()
            results.append((output.detach(), hidden.grad, [p.grad for p in model.parameters()]))
            if selected:
                assert calls == {0: 2, 1: 1, 2: 2, 3: 2, 4: 1}
                assert metadata['selected_layer_indices'] == [1, 4]
                assert metadata['cached_forward_calls'] == metadata['reused_forward_calls'] == 2
                assert metadata['cached_output_bytes'] == 0
            assert all(layer.replay_entries == 2 for layer in model.layers)
            assert set(shared) == set(range(5))
    for left, right in zip(results[0][:2], results[1][:2]):
        assert torch.equal(left, right)
    for left, right in zip(results[0][2], results[1][2]):
        assert torch.equal(left, right)


@pytest.fixture
def cpu_attention():
    calls, current = Counter(), [None]

    def forward(query, key, value, bias, cu_q, cu_k, max_q, max_k,
                dropout, mask_type, compute_lse=False, *, scale=None,
                seqlen_k=None, window_size=None):
        calls[current[0]] += 1
        output = torch.sigmoid(query * key + value)
        lse = torch.zeros(query.shape[0], query.shape[2], query.shape[1])
        seed = torch.zeros((), dtype=torch.int64)
        offset = torch.zeros((), dtype=torch.int64)
        return output, lse, seed, offset, query.shape[1], key.shape[1]

    library = torch.library.Library("aten", "IMPL", "CPU")
    try:
        library.impl("_efficient_attention_forward", forward)
        yield calls, current
    finally:
        library._destroy()


class ToyAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, bias):
        output, *_ = torch.ops.aten._efficient_attention_forward.default(
            query, key, value, bias, None, None, None, None, 0., 0, True)
        ctx.save_for_backward(query, key, output)
        return output

    @staticmethod
    def backward(ctx, incoming):
        query, key, output = ctx.saved_tensors
        incoming = incoming * output * (1 - output)
        return incoming * key, incoming * query, incoming, None


def model_classes(current, local=(True, False, True, True, False)):
    class Layer(torch.nn.Module):
        def __init__(self, index, sliding):
            super().__init__()
            self.self_attn = SimpleNamespace(is_sliding=sliding)
            self.scale = torch.nn.Parameter(torch.full((256,), .3))
            self.index, self.replay_entries = index, 0
            self.gradient_checkpointing = False

        def compute(self, hidden, shared):
            self.replay_entries += 1
            query = hidden * self.scale
            shared[self.index] = query
            current[0] = self.index
            bias = torch.ones(1) if self.self_attn.is_sliding else None
            output = ToyAttention.apply(query, query * .2, query * .1, bias)
            # This frozen chunk checkpoint is nested beneath the layer SAC.
            chunks = [checkpoint(lambda part: part.sin().square(), part,
                                 use_reentrant=False) for part in output.split(2, dim=1)]
            return hidden + torch.cat(chunks, dim=1) * .1

        def forward(self, hidden, shared):
            return self._gradient_checkpointing_func(self.compute, hidden, shared)

    class Base(torch.nn.Module):
        def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
            self.enable_kwargs = gradient_checkpointing_kwargs.copy()
            for layer in self.layers:
                layer.gradient_checkpointing = True
                layer._gradient_checkpointing_func = partial(checkpoint, **gradient_checkpointing_kwargs)
            return "unchanged return"

    class Text(Base):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Layer(i, kind) for i, kind in enumerate(local)])

        def forward(self, hidden, shared):
            for layer in self.layers:
                hidden = layer(hidden, shared)
            return hidden

    return Text, SimpleNamespace(Gemma4TextModel=Text)


def test_selected_local_cache_preserves_gradients_and_layer_side_effects(cpu_attention):
    calls, current = cpu_attention
    Text, gemma = model_classes(current)
    torch.manual_seed(401)
    original_input = torch.randn(1, 4, 8, 256)
    results = []
    for selected in (False, True):
        calls.clear()
        model, shared = Text(), {}
        hidden = original_input.clone().requires_grad_()
        context = binding(torch, gemma, enabled=True, local_layer_count=2) if selected else nullcontext(None)
        with context as metadata:
            assert model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False, "preserve_rng_state": True}) == "unchanged return"
            output = model(hidden, shared)
            output.square().sum().backward()
            results.append((output.detach(), hidden.grad, [p.grad for p in model.parameters()]))
            assert all(layer.replay_entries == 2 for layer in model.layers)
            assert set(shared) == set(range(5))
            assert model.enable_kwargs == {"use_reentrant": False, "preserve_rng_state": True}
            if selected:
                assert calls == {0: 2, 1: 1, 2: 1, 3: 1, 4: 1}
                assert metadata["selected_layer_indices"] == [1, 2, 3, 4]
                assert metadata["cached_forward_calls"] == metadata["reused_forward_calls"] == 4
                assert metadata["cached_output_bytes"] == 0
                assert metadata["peak_cached_output_bytes"] == metadata["saved_output_bytes_total"] > 0
            else:
                assert calls == {index: 2 for index in range(5)}
        assert "gradient_checkpointing_enable" not in Text.__dict__
        assert all("context_fn" not in layer._gradient_checkpointing_func.keywords for layer in model.layers)
    for control, candidate in zip(results[0][:2], results[1][:2]):
        assert torch.equal(control, candidate)
    for control, candidate in zip(results[0][2], results[1][2]):
        assert torch.equal(control, candidate)


def test_output_byte_limit_rejects_before_retaining(cpu_attention):
    _, current = cpu_attention
    Text, gemma = model_classes(current)
    model = Text()
    with binding(torch, gemma, enabled=True, local_layer_count=1, max_output_bytes=1) as metadata:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        with pytest.raises(RuntimeError, match="output-byte bound"):
            model(torch.zeros(1, 4, 8, 256, requires_grad=True), {})
        assert metadata["cached_output_bytes"] == metadata["cached_forward_calls"] == 0


def test_cache_is_consumed_between_training_updates(cpu_attention):
    _, current = cpu_attention
    Text, gemma = model_classes(current, local=(True,))
    model = Text()
    with binding(torch, gemma, enabled=True, local_layer_count=1) as metadata:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for step in range(3):
            model.zero_grad(set_to_none=True)
            output = model(torch.ones(1, 4, 8, 256, requires_grad=True), {})
            output.sum().backward()
            assert metadata["cached_output_bytes"] == 0
            assert metadata["cached_forward_calls"] == metadata["reused_forward_calls"] == step + 1
        assert metadata["saved_output_bytes_total"] == 3 * metadata["peak_cached_output_bytes"]


def test_defaults_select_last_eight_local_layers(cpu_attention):
    _, current = cpu_attention
    Text, gemma = model_classes(current, local=(True,) * 9 + (False, True))
    with binding(torch, gemma, enabled=True) as metadata:
        model = Text()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        assert metadata["selected_layer_indices"] == [2, 3, 4, 5, 6, 7, 8, 9, 10]
        assert "context_fn" in model.layers[9]._gradient_checkpointing_func.keywords


def test_sixteen_layer_cache_consumes_all_outputs(cpu_attention):
    calls, current = cpu_attention
    Text, gemma = model_classes(current, local=(True,) * 17 + (False,))
    with binding(torch, gemma, enabled=True, local_layer_count=16,
                 max_output_bytes=2300 * 2**20) as metadata:
        model = Text()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        output = model(torch.ones(1, 4, 8, 256, requires_grad=True), {})
        output.sum().backward()
        assert metadata["selected_layer_indices"] == list(range(1, 18))
        assert metadata["cached_forward_calls"] == metadata["reused_forward_calls"] == 17
        assert metadata["cached_output_bytes"] == 0
        assert metadata["max_output_bytes"] == 2300 * 2**20
        assert calls[0] == 2 and calls[17] == 1
        assert all(calls[index] == 1 for index in range(1, 17))


@pytest.mark.parametrize("kwargs", [{"use_reentrant": True},
                                    {"use_reentrant": False, "context_fn": lambda: None}])
def test_rejects_conflicting_checkpoint_contract(cpu_attention, kwargs):
    _, current = cpu_attention
    Text, gemma = model_classes(current)
    with binding(torch, gemma, enabled=True, local_layer_count=1):
        with pytest.raises(ValueError, match="original nonreentrant"):
            Text().gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)
