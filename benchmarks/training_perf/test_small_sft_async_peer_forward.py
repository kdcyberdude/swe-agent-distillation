"""Stream ownership, full weighted peer VJPs, cache lifetime and recipe seam."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import importlib.util
from pathlib import Path
from threading import local
from types import SimpleNamespace

import torch

from benchmarks.training_perf import small_sft_async_peer_forward as candidate
from benchmarks.training_perf import small_sft_int8_cache_probe as codec
from benchmarks.training_perf.test_small_sft_forward_cache import MLP, reference
from benchmarks.training_perf.test_small_sft_util50_mlp import CPUKernel, load
from benchmarks.training_perf.test_small_sft_util50_peer import Dist, Transport

HERE = Path(__file__).resolve().parent


def streams(monkeypatch):
    state, fences, records = local(), [], []
    class Stream:
        def __init__(self, kind='service'):
            self.kind = kind
        def wait_stream(self, other):
            fences.append((self.kind, other.kind))
    def current():
        if not hasattr(state, 'current'):
            state.current = Stream('owner')
        return state.current
    @contextmanager
    def use(stream):
        old, state.current = current(), stream
        try:
            yield
        finally:
            state.current = old
    monkeypatch.setattr(torch.cuda, 'Stream', Stream)
    monkeypatch.setattr(torch.cuda, 'current_stream', current)
    monkeypatch.setattr(torch.cuda, 'stream', use)
    monkeypatch.setattr(torch.Tensor, 'record_stream', lambda t, s: records.append((t, s)))
    return fences, records


def test_three_layers_two_updates_keep_weighted_gradients_and_only_final_flush(monkeypatch):
    fences, records = streams(monkeypatch)
    parent = candidate.build()
    bank = parent.load(HERE/'research/small_sft_util50_bank12_binding.py', 'async_test_bank')
    core = bank.original_load(HERE/'research/small_sft_util50_peer_bank.py', 'async_test_core')
    wire = Transport()
    peers = {r: core.PeerMLP(torch, Dist(wire, r), r, 3) for r in (0, 2)}
    modules = [torch.nn.Module() for _ in range(3)]
    for i, module in enumerate(modules):
        module.config = SimpleNamespace(layer_types=['sliding_attention', 'full_attention', 'sliding_attention'])
        parent.schedule_layers[module] = i
    torch.manual_seed(913)
    weight = torch.randn(7, 5, dtype=torch.float64)/3
    down = torch.randn(5, 7, dtype=torch.float64)/3
    def forward(module, x):
        return torch.nn.functional.linear(torch.tanh(torch.nn.functional.linear(x, weight)), down)
    def backward(module, x, gradient):
        with torch.enable_grad():
            leaf = x.detach().requires_grad_(True)
            return torch.autograd.grad(forward(module, leaf), leaf, gradient)[0]
    retained = []
    owners = {r: torch.cuda.Stream('owner') for r in (0, 2)}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for update in range(2):
            inputs = {r: torch.randn(1, n, 5, dtype=torch.float64) for r, n in [(0, 11), (2, 14)]}
            incoming = {r: torch.randn_like(x)*(r+1)/7 for r, x in inputs.items()}
            expected_y, expected_dx = {}, {}
            for r, x in inputs.items():
                leaf = x.detach().requires_grad_(True)
                y = leaf
                for module in modules:y = forward(module, y)
                expected_y[r] = y
                expected_dx[r] = torch.autograd.grad(y, leaf, incoming[r])[0]
            seen = []
            def execute(r):
                x, saved = inputs[r], []
                def observed(module, value):
                    if r == 0:
                        role = 'peer' if value.shape[1] == 3 else 'own'
                        seen.append((parent.schedule_layers[module], role, torch.cuda.current_stream().kind))
                    return forward(module, value)
                for i, module in enumerate(modules):
                    saved.append(x)
                    x = peers[r].forward(module, x, observed)
                    if r == 0:
                        assert peers[r].flushes == update+(i == 2)
                        assert torch.cuda.current_stream().kind == 'owner'
                y, gradient = x, incoming[r]
                for module, x in reversed(list(zip(modules, saved))):
                    gradient = peers[r].backward(module, x, gradient, backward)
                return y, gradient
            def at_rank(r):
                with torch.cuda.stream(owners[r]):
                    return execute(r)
            futures = {r: pool.submit(at_rank, r) for r in inputs}
            actual = {r: f.result(timeout=8) for r, f in futures.items()}
            for r, (y, dx) in actual.items():
                torch.testing.assert_close(y, expected_y[r], rtol=1e-13, atol=1e-13)
                torch.testing.assert_close(dx, expected_dx[r], rtol=1e-13, atol=1e-13)
                retained.append((y, y.clone(), dx, dx.clone()))
            assert seen == [(0, 'peer', 'service'), (0, 'own', 'owner'),
                            (1, 'own', 'owner'), (1, 'peer', 'service'),
                            (2, 'peer', 'service'), (2, 'own', 'owner')]
            assert all(torch.equal(y, sy) and torch.equal(dx, sd) for y, sy, dx, sd in retained)
            assert peers[0].receipt()['async_peer_forward']['pending_layers'] == 0
            assert peers[2].service is None
    assert fences == [('service', 'owner'), ('owner', 'service')]*2
    assert len(records) == 6 and all(s.kind == 'owner' for t, s in records)


def test_encoded_cache_records_owner_lifetime_and_keeps_exact_once_vjp(monkeypatch):
    fences, records = streams(monkeypatch)
    parent = candidate.build()
    owner = torch.cuda.current_stream()
    parent.async_peer_state['owner'] = owner
    store = parent.ForwardCache(torch, codec_module=codec, budgets={11: 4160}, first_module_only=False)
    fast = load('small_sft_util50_bf16_lean_epilogues.py');fast.gate._kernel = CPUKernel()
    mlp = MLP(11)
    x = torch.randn(1, 13, 5, dtype=torch.bfloat16)
    gradient = torch.randn_like(x)
    leaf = x.detach().requires_grad_(True)
    expected = torch.autograd.grad(reference(mlp, leaf, 4, set(range(4))), leaf, gradient)[0]
    call = store.begin_forward(mlp, x, 4)
    def produce(module, part):
        gate, up = module.gate_proj(part), module.up_proj(part)
        store.save_active(gate, up)
        return module.down_proj(torch.nn.functional.gelu(gate, approximate='tanh')*up)
    with torch.cuda.stream(torch.cuda.Stream()):
        for i, part in enumerate(x.split(4, 1)):store.produce(call, i, produce, mlp, part)
    encoded = [t for entry in store.entries.values() for packed in entry[1] for t in packed[:2]]
    assert len(records) == len(encoded) == 16
    assert all(a is b and stream is owner for (a, stream), b in zip(records, encoded))
    actual = store.vjp_parts(torch, fast, mlp, x.clone(), gradient, 4)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    store.assert_drained()
    assert store.saved == store.consumed == 4 and store.fallback == 0
    assert parent.async_peer_state['encoded_stream_records'] == 16
    store.release()


def test_binding_and_worker_retain_original_math_and_restoration(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    spec = importlib.util.spec_from_file_location('async_worker_test', HERE/'small_sft_async_peer_forward_run.py')
    worker = importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
    source = (HERE/'small_sft_forward_cache_run.py').read_text()
    changed = worker.rewrite(source)
    assert changed.replace("'../small_sft_async_peer_forward.py'", "'../small_sft_selective_schedule.py'", 1) == worker.parent.rewrite(source)
    assert candidate.binding.__wrapped__.__globals__['build'] is candidate.build
    assert candidate.build()._configure_math is candidate.current.current.configure_math
    compile(changed, 'async_forward_recipe', 'exec')
