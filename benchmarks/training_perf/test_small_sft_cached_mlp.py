"""Native BF16 VJP, bounded ownership, mutation guards and checkpoint replay."""
from contextlib import contextmanager
import sys

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from benchmarks.training_perf.small_sft_cached_mlp import ReconstructionCache, input_vjp
from benchmarks.training_perf import small_sft_cached_mlp_probe as probe
from benchmarks.training_perf.test_small_sft_util50_mlp import CPUKernel, load


@pytest.mark.parametrize('strided', [False, True])
def test_ragged_retained_vjp_matches_native_and_preserves_producer(strided):
    fast = load('small_sft_util50_bf16_lean_epilogues.py')
    fast.gate._kernel = CPUKernel()
    torch.manual_seed(621)
    raw = torch.randn((1, 26 if strided else 13, 5), dtype=torch.bfloat16)
    x = raw[:, ::2] if strided else raw
    dy = torch.randn_like(x)
    weights = [torch.randn(shape, dtype=torch.bfloat16) for shape in [(11, 5), (11, 5), (5, 11)]]
    original = [t.clone() for t in [x, dy, *weights]]
    expected = fast.input_vjp(torch, x, dy, *weights)
    produced = probe.prepare(torch, fast, x, weights, 4)
    snapshots = [(g.clone(), u.clone()) for g, u in produced]
    for _ in range(2):
        iterator = iter(produced)
        actual = torch.cat([probe.input_vjp(torch, fast, part, grad, weights, iterator)
                            for part, grad in zip(x.split(4, 1), dy.split(4, 1))], 1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        with pytest.raises(StopIteration):
            next(iterator)
        assert all(torch.equal(a, b) for pair, old in zip(produced, snapshots) for a, b in zip(pair, old))
    assert all(torch.equal(t, old) for t, old in zip([x, dy, *weights], original))


def test_budget_duplicate_consumption_and_mutation_guards():
    g, u = [torch.randn((1, 4, 11), dtype=torch.bfloat16) for _ in range(2)]
    size = 2 * g.numel() * g.element_size()
    cache = ReconstructionCache(max_bytes=size)
    assert cache.save(torch, ('layer', 0), g, u)
    assert not cache.save(torch, ('layer', 1), g.clone(), u.clone())
    with pytest.raises(ValueError, match='already exists'):
        cache.save(torch, ('layer', 0), g, u)
    with pytest.raises(RuntimeError, match='exactly once'):
        cache.assert_drained()
    pair = cache.take(('layer', 0))
    assert [t.data_ptr() for t in pair] == [g.data_ptr(), u.data_ptr()]
    with pytest.raises(KeyError):
        cache.take(('layer', 0))
    cache.assert_drained()
    assert cache.receipt() == dict(max_bytes=size, bytes=0, peak_bytes=size, saved=1, consumed=1, skipped=1, entries=0)
    assert cache.save(torch, ('layer', 0), g, u)
    g.add_(1)
    with pytest.raises(RuntimeError, match='mutated'):
        cache.take(('layer', 0))
    assert cache.bytes == size and cache.consumed == 1


def test_budget_counts_backing_storage_and_deduplicates_paired_views():
    backing = [torch.zeros(1024, dtype=torch.bfloat16) for _ in range(2)]
    g, u = [base[:44].view(1, 4, 11) for base in backing]
    cache = ReconstructionCache(max_bytes=2 * g.numel() * g.element_size())
    assert g.is_contiguous() and u.is_contiguous()
    assert not cache.save(torch, 'large_views', g, u)
    assert cache.bytes == 0 and cache.entries == {}
    paired = torch.zeros(2, 1, 4, 11, dtype=torch.bfloat16)
    assert cache.save(torch, 'paired', *paired.unbind(0))
    assert cache.bytes == paired.untyped_storage().nbytes()
    cache.take('paired')
    cache.assert_drained()
    with pytest.raises(ValueError, match='Disjoint'):
        cache.save(torch, 'overlap', paired[0], paired[0])


def test_checkpoint_replay_consumes_outputs_and_reconstructions_once():
    fast = load('small_sft_util50_bf16_lean_epilogues.py')
    fast.gate._kernel = CPUKernel()
    torch.manual_seed(622)
    gate, up, down = [torch.nn.Linear(a, b, bias=False).bfloat16().requires_grad_(False)
                      for a, b in [(5, 11), (5, 11), (11, 5)]]
    weights = (gate.weight, up.weight, down.weight)
    cache = ReconstructionCache(max_bytes=1024)
    state = dict(replay=False, outputs={}, forward=0, reused=0)
    calls = []
    handles = [m.register_forward_hook(lambda m, a, o: calls.append(m)) for m in (gate, up, down)]

    @contextmanager
    def phase(replay):
        previous = state['replay']
        state['replay'] = replay
        try:
            yield
        finally:
            state['replay'] = previous

    class Frozen(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            if state['replay']:
                state['reused'] += 1
                return state['outputs'].pop('layer')
            g, u = gate(x), up(x)
            assert cache.save(torch, 'layer', g, u)
            output = down(fast.middle(torch, g, u))
            state['outputs']['layer'] = output.detach()
            state['forward'] += 1
            return output

        @staticmethod
        def backward(ctx, incoming):
            _ = ctx.saved_tensors  # Trigger the nonreentrant checkpoint replay.
            return input_vjp(torch, fast, cache.take('layer'), incoming, weights)

    for update in range(2):
        x = torch.randn((1, 13, 5), dtype=torch.bfloat16, requires_grad=True)
        incoming = torch.randn_like(x)
        native = down(torch.nn.functional.gelu(gate(x), approximate='tanh') * up(x))
        expected = torch.autograd.grad(native, x, incoming)[0]
        calls.clear()
        actual = checkpoint(Frozen.apply, x, use_reentrant=False,
                            context_fn=lambda: (phase(False), phase(True)))
        gradient = torch.autograd.grad(actual, x, incoming)[0]
        torch.testing.assert_close(actual, native, rtol=0, atol=0)
        torch.testing.assert_close(gradient, expected, rtol=0, atol=0)
        cache.assert_drained()
        assert state['outputs'] == {} and state['forward'] == state['reused'] == update + 1
        assert calls == [gate, up, down]
    for handle in handles:
        handle.remove()


def test_partial_budget_keeps_peer_roles_and_fallback_gradients_separate():
    fast = load('small_sft_util50_bf16_lean_epilogues.py')
    fast.gate._kernel = CPUKernel()
    torch.manual_seed(623)
    weights = [torch.randn(shape, dtype=torch.bfloat16) for shape in [(11, 5), (11, 5), (5, 11)]]
    examples = [(torch.randn(1, 13, 5, dtype=torch.bfloat16),
                 torch.randn(1, 13, 5, dtype=torch.bfloat16)) for _ in range(2)]
    expected = [fast.input_vjp(torch, x, dy, *weights) for x, dy in examples]
    cache = ReconstructionCache(max_bytes=4 * 2 * 4 * 11 * 2)
    selected = set()
    for role, (x, _) in enumerate(examples):
        for index, part in enumerate(x.split(4, 1)):
            pair = [fast.product(torch, part, w) for w in weights[:2]]
            if cache.save(torch, ('layer', role, index), *pair):
                selected.add((role, index))
    assert 0 < cache.skipped < 8 and cache.peak_bytes <= cache.max_bytes
    for role in reversed(range(2)):
        x, dy = examples[role]
        pieces = {}
        for index, (part, incoming) in reversed(list(enumerate(zip(x.split(4, 1), dy.split(4, 1))))):
            pieces[index] = (input_vjp(torch, fast, cache.take(('layer', role, index)), incoming, weights)
                             if (role, index) in selected else fast.input_vjp(torch, part, incoming, *weights))
        actual = torch.cat([pieces[index] for index in sorted(pieces)], 1)
        torch.testing.assert_close(actual, expected[role], rtol=0, atol=0)
    cache.assert_drained()
    assert cache.saved == cache.consumed == len(selected)


def test_invalid_cache_geometry_and_CPU_probe_factory(monkeypatch):
    cache = ReconstructionCache(max_bytes=1024)
    with pytest.raises(ValueError, match='BF16'):
        cache.save(torch, 0, torch.zeros(2, 3), torch.zeros(2, 3))
    monkeypatch.setattr(sys, 'argv', ['cache-probe', '--help'])
    with pytest.raises(SystemExit) as error:
        probe.main()
    assert error.value.code == 0
