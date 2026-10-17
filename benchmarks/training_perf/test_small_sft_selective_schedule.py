"""Reordered MLP roles preserve encoded contexts, outputs and weighted VJPs."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import gc
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import weakref

import pytest
import torch

from benchmarks.training_perf import small_sft_selective_schedule as candidate
from benchmarks.training_perf import small_sft_int8_cache_probe as codec
from benchmarks.training_perf.test_small_sft_forward_cache import MLP, reference
from benchmarks.training_perf.test_small_sft_util50_mlp import CPUKernel, load
from benchmarks.training_perf.test_small_sft_util50_peer import Dist, Transport

HERE = Path(__file__).resolve().parent


@pytest.mark.parametrize('forward_order', [('own', 'peer'), ('peer', 'own')])
@pytest.mark.parametrize('backward_order', [('own', 'peer'), ('peer', 'own')])
def test_cache_matches_rematerialized_inputs_in_either_role_order(forward_order, backward_order):
    parent = candidate.build()
    store = parent.ForwardCache(torch, codec_module=codec, budgets={11: 4160}, first_module_only=False)
    fast = load('small_sft_util50_bf16_lean_epilogues.py')
    fast.gate._kernel = CPUKernel()
    mlp = MLP(11)
    for _ in range(2):
        inputs = {role: torch.randn(1, rows, 5, dtype=torch.bfloat16) for role, rows in [('own', 13), ('peer', 9)]}
        incoming = {role: torch.randn_like(x) for role, x in inputs.items()}
        expected = {}
        for role in forward_order:
            x = inputs[role]
            leaf = x.detach().requires_grad_(True)
            y = reference(mlp, leaf, 4, set(range((x.shape[1]+3)//4)))
            expected[role] = torch.autograd.grad(y, leaf, incoming[role])[0]
            call = store.begin_forward(mlp, x, 4)

            def producer(module, part):
                gate, up = module.gate_proj(part), module.up_proj(part)
                store.save_active(gate, up)
                return module.down_proj(torch.nn.functional.gelu(gate, approximate='tanh')*up)
            for index, part in enumerate(x.split(4, 1)):
                store.produce(call, index, producer, mlp, part)
        for role in backward_order:
            # Non-reentrant decoder replay can recreate the whole MLP input.
            replayed = inputs[role].clone()
            assert replayed.data_ptr() != inputs[role].data_ptr()
            actual = store.vjp_parts(torch, fast, mlp, replayed, incoming[role], 4)
            torch.testing.assert_close(actual, expected[role], rtol=0, atol=0)
        store.assert_drained()
    assert store.saved == store.consumed == 14 and store.fallback == 0
    assert parent.schedule_state['cache_matches'] == 4
    assert parent.schedule_state['cache_reorders'] == (0 if forward_order == backward_order else 2)
    store.release()


def test_ambiguous_whole_invocations_fail_before_cache_consumption():
    parent = candidate.build()
    store = parent.ForwardCache(torch, codec_module=codec, budgets={11: 0}, first_module_only=False)
    mlp = MLP(11)
    x = torch.randn(1, 13, 5, dtype=torch.bfloat16)
    for _ in range(2):
        store.begin_forward(mlp, x.clone(), 4)
    with pytest.raises(RuntimeError, match='ambiguous'):
        store.vjp_parts(torch, None, mlp, x, x, 4)
    assert store.consumed == 0
    store.release()


@pytest.mark.parametrize('layer', [0, 3, 4])
def test_selected_stage_transport_preserves_repeated_weighted_vjp(layer):
    parent = candidate.build()
    bank = parent.load(HERE/'research/small_sft_util50_bank12_binding.py', 'selective_test_bank')
    core = bank.original_load(HERE/'research/small_sft_util50_peer_bank.py', 'selective_test_core')
    wire = Transport()
    peers = {rank: core.PeerMLP(torch, Dist(wire, rank), rank, 3) for rank in (0, 2)}
    token = torch.nn.Module()
    token.config = SimpleNamespace(layer_types=['full_attention' if i % 5 == 4 else 'sliding_attention' for i in range(35)])
    parent.schedule_layers[token] = layer
    torch.manual_seed(489)
    weight = torch.randn(7, 5, dtype=torch.float64)
    down = torch.randn(5, 7, dtype=torch.float64)

    def forward(_, x):
        return torch.nn.functional.linear(torch.tanh(torch.nn.functional.linear(x, weight)), down)

    def backward(_, x, gradient):
        with torch.enable_grad():
            leaf = x.detach().requires_grad_(True)
            return torch.autograd.grad(forward(None, leaf), leaf, gradient)[0]

    retained = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for _ in range(2):
            inputs = {r: torch.randn(1, n, 5, dtype=weight.dtype) for r, n in [(0, 11), (2, 14)]}
            gradients = {r: torch.zeros_like(x) for r, x in inputs.items()}
            for r, n in [(0, 2), (2, 5)]:
                gradients[r][:, -n:] = torch.randn(1, n, 5, dtype=weight.dtype)/7
            expected_y = {r: forward(token, x) for r, x in inputs.items()}
            expected_dx = {r: backward(token, inputs[r], gradients[r]) for r in inputs}
            orders = {r: [] for r in inputs}

            def observe(r, function, module, x, *args):
                orders[r].append('peer' if r == 0 and x.shape[1] == 3 else 'own')
                return function(module, x, *args)

            futures = {r: pool.submit(peers[r].forward, token, inputs[r],
                                     lambda m, x, r=r: observe(r, forward, m, x)) for r in inputs}
            ys = {r: f.result(timeout=8) for r, f in futures.items()}
            assert orders[0] == (['own', 'peer'] if layer == 4 else ['peer', 'own'])
            orders = {r: [] for r in inputs}
            futures = {r: pool.submit(peers[r].backward, token, inputs[r], gradients[r],
                                     lambda m, x, g, r=r: observe(r, backward, m, x, g)) for r in inputs}
            dxs = {r: f.result(timeout=8) for r, f in futures.items()}
            assert orders[0] == (['own', 'peer'] if layer == 3 else ['peer', 'own'])
            for r in inputs:
                torch.testing.assert_close(ys[r], expected_y[r], rtol=1e-13, atol=1e-13)
                torch.testing.assert_close(dxs[r], expected_dx[r], rtol=1e-13, atol=1e-13)
                retained.append((ys[r], ys[r].clone(), dxs[r], dxs[r].clone()))
            torch.testing.assert_close(sum(inputs[r].flatten(0, 1).T@dxs[r].flatten(0, 1) for r in inputs),
                                       sum(inputs[r].flatten(0, 1).T@expected_dx[r].flatten(0, 1) for r in inputs),
                                       rtol=1e-13, atol=1e-13)
            assert all(torch.equal(y, saved_y) and torch.equal(dx, saved_dx) for y, saved_y, dx, saved_dx in retained)
    assert all(p.receipt()['bytes'] == 0 for p in peers.values())
    assert parent.schedule_state['own_first_forward_layers'] == ([4, 4] if layer == 4 else [])
    assert parent.schedule_state['own_first_backward_layers'] == ([3, 3] if layer == 3 else [])


def test_constructor_uses_weak_identity_and_restores(monkeypatch):
    parent = candidate.build()
    state = {}

    @contextmanager
    def bound(*args, **kwargs):
        yield state
    parent.binding = bound
    monkeypatch.setattr(candidate, 'build', lambda: parent)

    class LayerMLP(torch.nn.Module):
        def __init__(self, config, layer_idx):
            super().__init__()
            self.config = config
    original = LayerMLP.__init__
    with candidate.binding(torch, SimpleNamespace(Gemma4TextMLP=LayerMLP), enabled=True, resident=True):
        module = LayerMLP(SimpleNamespace(), 4)
        assert parent.schedule_layers[module] == 4
        ref = weakref.ref(module)
        del module
        gc.collect()
        assert ref() is None
    assert LayerMLP.__init__ is original and state['selective_schedule']['constructor_restored']


def test_owned_source_composition(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    path = HERE/'small_sft_selective_schedule_run.py'
    spec = importlib.util.spec_from_file_location('selective_worker_test', path)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    source = (HERE/'small_sft_forward_cache_run.py').read_text()
    assert worker.rewrite(source).replace("'../small_sft_selective_schedule.py'", "'../small_sft_zero_reconstruction_binding.py'", 1) == worker.parent.rewrite(source)
    original = (HERE/'research/small_sft_util50_peer_mlp.py').read_text()
    changed = candidate.rewrite_transport(original)
    assert changed.count('_own_first(module,') == 2
    with pytest.raises(ValueError, match='Exact'):
        candidate.rewrite_transport(changed)
    assert candidate.build()._configure_math is candidate.current.configure_math
