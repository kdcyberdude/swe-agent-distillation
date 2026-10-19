"""Both partition sizes retain inputs, persistent workspace ownership and VJPs."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch

from benchmarks.training_perf import small_sft_layer_rows as candidate
from benchmarks.training_perf.test_small_sft_util50_peer import Dist, Transport

HERE = Path(__file__).resolve().parent


def test_stage_policy_and_original_capacity_bounds():
    module = SimpleNamespace(config=SimpleNamespace(layer_types=[
        'full_attention' if i % 5 == 4 else 'sliding_attention' for i in range(35)]))
    rows = [candidate.peer_rows(module, i) for i in range(35)]
    assert rows == [8192, 8192, 8192, 16384, 16384]*7
    assert (15*32768-sum(rows[:15]))*12480 == 3987210240 < 4*2**30
    assert (15*32768+sum(rows[:15]))*12480 < 10*2**30
    assert sum(rows)*1536*2 == 1233125376 < 2*2**30


def test_two_workspace_sizes_repeated_weighted_transport():
    parent = candidate.build()
    bank = parent.load(HERE/'research/small_sft_util50_bank12_binding.py', 'layer_rows_test_bank')
    core = bank.original_load(HERE/'research/small_sft_util50_peer_bank.py', 'layer_rows_test_core')
    wire = Transport()
    peers = {rank: core.PeerMLP(torch, Dist(wire, rank), rank, 12288) for rank in (0, 2)}
    modules = {}
    for layer in (0, 3, 4):
        module = torch.nn.Module()
        module.config = SimpleNamespace(layer_types=[
            'full_attention' if i % 5 == 4 else 'sliding_attention' for i in range(35)])
        parent.schedule_layers[module] = layer
        modules[layer] = module
    torch.manual_seed(823)
    weight = torch.randn(5, 5, dtype=torch.float64)

    def forward(_, x):
        return (x@weight).tanh()

    def backward(_, x, incoming):
        return (incoming*(1-(x@weight).tanh().square()))@weight.T

    retained = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for _ in range(2):
            inputs, gradients = {}, {}
            for layer, module in modules.items():
                x = {r: torch.randn(1, n, 5, dtype=weight.dtype) for r, n in ((0, 20001), (2, 32779))}
                g = {r: torch.randn_like(t)/7 for r, t in x.items()}
                inputs[layer], gradients[layer] = x, g
                jobs = {r: pool.submit(peers[r].forward, module, t, forward) for r, t in x.items()}
                for r, job in jobs.items():
                    y = job.result(timeout=10)
                    torch.testing.assert_close(y, forward(module, x[r]), rtol=1e-13, atol=1e-13)
                    retained.append((y, y.clone()))
            for layer, module in reversed(list(modules.items())):
                x, g = inputs[layer], gradients[layer]
                jobs = {r: pool.submit(peers[r].backward, module, t, g[r], backward) for r, t in x.items()}
                for r, job in jobs.items():
                    dx = job.result(timeout=10)
                    torch.testing.assert_close(dx, backward(module, x[r], g[r]), rtol=1e-13, atol=1e-13)
                    retained.append((dx, dx.clone()))
            assert all(torch.equal(t, before) for t, before in retained)
    for rank, peer in peers.items():
        receipt = peer.receipt()
        assert receipt['row_calls']['forward'] == [[0,8192],[3,16384],[4,16384]]*2
        assert receipt['row_calls']['backward'] == [[4,16384],[3,16384],[0,8192]]*2
        assert receipt['workspace_rows'] == receipt['outbound_rows'] == [8192,16384]
        assert receipt['workspace_bytes'] == receipt['outbound_bytes'] == (8192+16384)*5*8
        assert receipt['input_bank_count'] == (3 if rank == 0 else 0)
        assert receipt['input_bank_bytes'] == ((8192+2*16384)*5*8 if rank == 0 else 0)
        assert receipt['forwards'] == receipt['backwards'] == 6


def test_exact_worker_and_unchanged_math(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    path = HERE/'small_sft_layer_rows_run.py'
    spec = importlib.util.spec_from_file_location('layer_rows_worker_test', path)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    source = (HERE/'small_sft_forward_cache_run.py').read_text()
    assert worker.rewrite(source).replace("'../small_sft_layer_rows.py'", "'../small_sft_selective_schedule.py'", 1) == worker.parent.rewrite(source)
    assert candidate.build()._configure_math is candidate.current.current.configure_math
    assert candidate.binding.__wrapped__.__globals__['build'] is candidate.build
