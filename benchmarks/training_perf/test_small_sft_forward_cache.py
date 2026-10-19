"""Genuine producer/checkpoint composition, peer FIFO, fallback and buffer ownership."""
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from benchmarks.training_perf import small_sft_forward_cache as candidate
from benchmarks.training_perf import small_sft_int8_cache_probe as reference_codec
from benchmarks.training_perf.test_small_sft_util50_mlp import CPUKernel, load


class MLP(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate_proj = torch.nn.Linear(5, width, bias=False)
        self.up_proj = torch.nn.Linear(5, width, bias=False)
        self.down_proj = torch.nn.Linear(width, 5, bias=False)
        self.bfloat16().requires_grad_(False)

    def forward(self, x):
        return self.down_proj(torch.nn.functional.gelu(self.gate_proj(x), approximate='tanh') * self.up_proj(x))


def reference(module, x, chunk, cached_parts):
    pieces = []
    for index, part in enumerate(x.split(chunk, 1)):
        g, u = module.gate_proj(part), module.up_proj(part)
        native = module.down_proj(torch.nn.functional.gelu(g, approximate='tanh') * u)
        if index in cached_parts:
            qg = reference_codec.unpack(torch, reference_codec.pack(torch, g))
            qu = reference_codec.unpack(torch, reference_codec.pack(torch, u))
            sg, su = qg + (g - g.detach()), qu + (u - u.detach())
            surrogate = module.down_proj(torch.nn.functional.gelu(sg, approximate='tanh') * su)
            native = native.detach() + (surrogate - surrogate.detach())
        pieces.append(native)
    return torch.cat(pieces, 1)


@pytest.mark.parametrize('cap,chunk', [((8, 9), 2048), ((12, 0), 16384)])
def test_actual_binding_checkpoint_two_updates_preserves_producers_and_restores(monkeypatch, cap, chunk):
    torch.manual_seed(859)

    class Layer(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.mlp = MLP(width)
            self._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)

        def forward(self, x):
            return self.mlp(x)

    class Text(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Layer(11), Layer(13)])

        def gradient_checkpointing_enable(self):
            return None

        def forward(self, x):
            for layer in self.layers:
                x = layer._gradient_checkpointing_func(layer, x)
            return x

    fast = load('small_sft_util50_bf16_lean_epilogues.py')
    fast.gate._kernel = CPUKernel()
    bank = load('small_sft_util50_bank12_binding.py')
    real_load = bank.original_load

    class Echo:
        def __init__(self, t, d, rank, rows):
            assert rows == 12288
            self.calls = self.backwards = 0

        def forward(self, module, x, run):
            self.calls += 1
            return run(module, x)

        def backward(self, module, x, g, run):
            self.backwards += 1
            return run(module, x, g)

        def receipt(self):
            assert self.calls == self.backwards == 4
            return dict(bytes=0, forwards=self.calls, backwards=self.backwards)

    def loader(path, name):
        if path.name == 'small_sft_util50_bf16_lean_epilogues.py':
            return fast
        if path.name == 'small_sft_util50_peer_bank.py':
            return SimpleNamespace(PeerMLP=Echo)
        return real_load(path, name)

    monkeypatch.setattr(bank, 'original_load', loader)
    native_load = candidate.load
    monkeypatch.setattr(candidate, 'load', lambda path, name: bank if path.name == 'small_sft_util50_bank12_binding.py' else native_load(path, name))
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda: cap)
    monkeypatch.setattr(dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(dist, 'get_world_size', lambda: 6)
    monkeypatch.setattr(dist, 'get_rank', lambda: 2 if cap[0] == 8 else 0)
    budgets = {width: 2 * ((chunk * width + 255) // 256) * 260 for width in (11, 13)}
    store = candidate.ForwardCache(torch, codec_module=reference_codec, budgets=budgets)
    gemma = SimpleNamespace(Gemma4TextMLP=MLP, Gemma4TextModel=Text)
    model = Text()
    original = MLP.forward, Text.gradient_checkpointing_enable, fast.gate.apply
    old_checkpoints = [layer._gradient_checkpointing_func for layer in model.layers]
    calls = []
    hooks = [projection.register_forward_hook(lambda m, a, o: calls.append(m))
             for layer in model.layers for projection in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj)]
    with candidate.binding(torch, gemma, enabled=True, cache=store) as state:
        model.gradient_checkpointing_enable()
        for _ in range(2):
            x = torch.randn(1, chunk + 3, 5, dtype=torch.bfloat16, requires_grad=True)
            incoming = torch.randn_like(x)
            leaf = x.detach().requires_grad_(True)
            expected = leaf
            for layer in model.layers:
                expected = reference(layer.mlp, expected, chunk, {0})
            expected_dx = torch.autograd.grad(expected, leaf, incoming)[0]
            calls.clear()
            actual = model(x)
            actual_dx = torch.autograd.grad(actual, x, incoming)[0]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(actual_dx, expected_dx, rtol=0, atol=0)
            assert len(calls) == 12  # Two chunks, two MLPs, three useful projections.
            store.assert_drained()
        assert state['saved'] == state['reused'] == 4
    assert (MLP.forward, Text.gradient_checkpointing_enable, fast.gate.apply) == original
    assert [layer._gradient_checkpointing_func for layer in model.layers] == old_checkpoints
    assert store.final_receipt['saved'] == store.final_receipt['consumed'] == 4
    assert store.final_receipt['skipped'] == store.final_receipt['fallback'] == 4
    assert not store.entries and not store.pending and not store.selected
    for hook in hooks:
        hook.remove()


def test_peer_fifo_same_shapes_changed_updates_and_one_use():
    torch.manual_seed(860)
    module = MLP(11)
    fast = load('small_sft_util50_bf16_lean_epilogues.py'); fast.gate._kernel = CPUKernel()
    store = candidate.ForwardCache(torch, codec_module=reference_codec, budgets={11: 4160})
    buffers = [torch.empty(1, 13, 5, dtype=torch.bfloat16) for _ in range(2)]
    for _ in range(2):
        gradients, expected = [], []
        for x in buffers:
            x.copy_(torch.randn_like(x))
            g = torch.randn_like(x); gradients.append(g)
            leaf = x.detach().requires_grad_(True)
            y = reference(module, leaf, 4, {0, 1, 2, 3})
            expected.append(torch.autograd.grad(y, leaf, g)[0])
            call = store.begin_forward(module, x, 4)

            def produce(m, part):
                gate, up = m.gate_proj(part), m.up_proj(part)
                store.save_active(gate, up)
                return m.down_proj(torch.nn.functional.gelu(gate, approximate='tanh') * up)
            for index, part in enumerate(x.split(4, 1)):
                store.produce(call, index, produce, module, part)
        # Both receiver role calls have identical shapes and different values.
        for x, g, dx in zip(buffers, gradients, expected):
            actual = store.vjp_parts(torch, fast, module, x, g, 4)
            torch.testing.assert_close(actual, dx, rtol=0, atol=0)
        store.assert_drained()
    assert store.saved == store.consumed == 16 and store.serial == 4
    with pytest.raises(IndexError):
        store.vjp_parts(torch, fast, module, buffers[0], gradients[0], 4)
    store.release()


def test_mutation_failure_releases_owned_stores_and_budget_admission():
    module = MLP(11)
    fast = load('small_sft_util50_bf16_lean_epilogues.py'); fast.gate._kernel = CPUKernel()
    store = candidate.ForwardCache(torch, codec_module=reference_codec, budgets={11: 520})
    x = torch.randn(1, 4, 5, dtype=torch.bfloat16)
    call = store.begin_forward(module, x, 4)
    store.active = (call, 0)
    store.save_active(module.gate_proj(x), module.up_proj(x)); store.active = None
    pair = next(iter(store.entries.values()))[1]
    pair[0][0].add_(1)
    with pytest.raises(RuntimeError, match='mutated'):
        store.vjp_parts(torch, fast, module, x, x, 4)
    assert store.receipt()['bytes'][11] == 520 and store.consumed == 0
    store.release()
    assert not store.entries and not store.pending and not store.selected
    assert store.final_receipt['entries'] == 1
    with pytest.raises(ValueError, match='nonnegative'):
        candidate.ForwardCache(torch, budgets={11: -1})
    with pytest.raises(ValueError, match='Explicit'):
        with candidate.binding(torch, None):
            pass


def test_zero_budget_and_nonselected_module_use_native_fallback():
    fast = load('small_sft_util50_bf16_lean_epilogues.py'); fast.gate._kernel = CPUKernel()
    store = candidate.ForwardCache(torch, codec_module=reference_codec, budgets={11: 0})
    for module in (MLP(11), MLP(11)):
        x = torch.randn(1, 13, 5, dtype=torch.bfloat16)
        incoming = torch.randn_like(x)
        leaf = x.detach().requires_grad_(True)
        expected = torch.autograd.grad(module(leaf), leaf, incoming)[0]
        call = store.begin_forward(module, x, 4)

        def produce(m, part):
            gate, up = m.gate_proj(part), m.up_proj(part)
            store.save_active(gate, up)
            return m.down_proj(torch.nn.functional.gelu(gate, approximate='tanh') * up)
        for index, part in enumerate(x.split(4, 1)):
            store.produce(call, index, produce, module, part)
        actual = store.vjp_parts(torch, fast, module, x, incoming, 4)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        store.assert_drained()
    assert store.saved == store.consumed == 0
    assert store.fallback == 8 and store.skipped == 4 and store.serial == 1


def test_all_modules_share_budget_and_consume_in_reverse_layer_order():
    fast = load('small_sft_util50_bf16_lean_epilogues.py'); fast.gate._kernel = CPUKernel()
    store = candidate.ForwardCache(torch, codec_module=reference_codec,
                                   budgets={11: 2080}, first_module_only=False)
    cases = []
    for layer in range(2):
        module = MLP(11)
        x = torch.randn(1, 13, 5, dtype=torch.bfloat16)
        incoming = torch.randn_like(x)
        leaf = x.detach().requires_grad_(True)
        expected = torch.autograd.grad(reference(module, leaf, 4, {0, 1, 2, 3} if layer == 0 else set()),
                                       leaf, incoming)[0]
        call = store.begin_forward(module, x, 4)

        def produce(m, part):
            gate, up = m.gate_proj(part), m.up_proj(part)
            store.save_active(gate, up)
            return m.down_proj(torch.nn.functional.gelu(gate, approximate='tanh') * up)
        for index, part in enumerate(x.split(4, 1)):
            store.produce(call, index, produce, module, part)
        cases.append((module, x, incoming, expected))
    assert store.receipt()['selected_modules'] == 2 and store.bytes[11] == 2080
    for module, x, incoming, expected in reversed(cases):
        actual = store.vjp_parts(torch, fast, module, x, incoming, 4)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    store.assert_drained()
    assert store.saved == store.consumed == store.skipped == store.fallback == 4
    store.release()
    assert not store.modules


def test_pool_release_follows_reference_release_and_preserves_retry_counters():
    calls = []
    stats = dict(num_alloc_retries=1, num_ooms=0)
    fake = SimpleNamespace(cuda=SimpleNamespace(
        is_initialized=lambda: True, memory_stats=lambda: stats,
        synchronize=lambda: calls.append('sync')))
    store = candidate.ForwardCache(fake, budgets={11: 0})
    store.selected[11] = object()
    store.modules.add(object())

    def empty():
        assert not store.entries and not store.pending and not store.selected and not store.modules
        calls.append('empty')
    fake.cuda.empty_cache = empty
    store.release()
    assert calls == ['sync', 'empty']
    assert store.final_receipt['allocator_before_pool_release']['num_alloc_retries'] == 1
    assert store.final_receipt['allocator_after_pool_release']['num_alloc_retries'] == 1
