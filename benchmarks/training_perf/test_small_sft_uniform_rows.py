"""Uniform row transfer preserves persistent storage, weighted VJPs and binding."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch

from benchmarks.training_perf import small_sft_uniform_rows as candidate
from benchmarks.training_perf.test_small_sft_util50_peer import Dist,Transport

HERE = Path(__file__).resolve().parent


def test_capacity_and_unchanged_frozen_math():
    rows = candidate.ROWS
    assert rows == 15360
    assert 15*(32768-rows)*12480 < 4*2**30
    assert 15*(32768+rows)*12480 < 10*2**30
    assert 35*rows*1536*2 < 2*2**30
    assert candidate.build()._configure_math is candidate.current.current.configure_math


def test_three_layers_two_updates_keep_full_weighted_vjp_and_retained_buffers():
    parent = candidate.build()
    bank = parent.load(HERE/'research/small_sft_util50_bank12_binding.py','uniform_test_bank')
    core = bank.original_load(HERE/'research/small_sft_util50_peer_bank.py','uniform_test_core')
    wire = Transport()
    peers = {rank:core.PeerMLP(torch,Dist(wire,rank),rank,12288) for rank in (0,2)}
    modules = []
    for layer in (0,3,4):
        module = torch.nn.Module()
        module.config = SimpleNamespace(layer_types=[
            'full_attention' if i%5 == 4 else 'sliding_attention' for i in range(35)])
        parent.schedule_layers[module] = layer
        modules.append(module)
    generator = torch.Generator().manual_seed(538)
    weight = torch.randn((5,5),generator=generator,dtype=torch.float64)

    def forward(_,x):
        return (x@weight).tanh()

    def backward(_,x,incoming):
        return (incoming*(1-(x@weight).tanh().square()))@weight.T

    retained = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for _ in range(2):
            data = []
            for module in modules:
                inputs = {r:torch.randn((1,n,5),generator=generator,dtype=torch.float64)
                          for r,n in ((0,32140),(2,32768))}
                gradients = {r:torch.randn(t.shape,generator=generator,dtype=t.dtype)/7 for r,t in inputs.items()}
                data.append((module,inputs,gradients))
                futures = {r:pool.submit(peers[r].forward,module,x,forward) for r,x in inputs.items()}
                for rank,future in futures.items():
                    actual = future.result(timeout=10)
                    torch.testing.assert_close(actual,forward(module,inputs[rank]),rtol=1e-13,atol=1e-13)
                    retained.append((actual,actual.clone()))
            for module,inputs,gradients in reversed(data):
                futures = {r:pool.submit(peers[r].backward,module,x,gradients[r],backward) for r,x in inputs.items()}
                actual = {r:future.result(timeout=10) for r,future in futures.items()}
                expected = {r:backward(module,x,gradients[r]) for r,x in inputs.items()}
                for rank,dx in actual.items():
                    torch.testing.assert_close(dx,expected[rank],rtol=1e-13,atol=1e-13)
                    retained.append((dx,dx.clone()))
                torch.testing.assert_close(sum(inputs[r].flatten(0,1).T@actual[r].flatten(0,1) for r in inputs),
                                           sum(inputs[r].flatten(0,1).T@expected[r].flatten(0,1) for r in inputs),rtol=1e-13,atol=1e-13)
            assert all(torch.equal(t,copy) for t,copy in retained)
    for rank,peer in peers.items():
        row = peer.receipt()
        assert row['rows'] == candidate.ROWS and row['bytes'] == 0
        assert row['forwards'] == row['backwards'] == 6
        assert row['input_bank_count'] == (3 if rank == 0 else 0)
        assert row['input_bank_bytes'] == (3*15360*5*8 if rank == 0 else 0)
        assert row['workspace_bytes'] == row['outbound_bytes'] == 15360*5*8


def test_owned_binding_worker_inverse_and_constructor_restoration(monkeypatch):
    import importlib.util
    monkeypatch.syspath_prepend(str(HERE))
    path = HERE/'small_sft_uniform_rows_run.py'
    spec = importlib.util.spec_from_file_location('uniform_worker',path)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    source = (HERE/'small_sft_forward_cache_run.py').read_text()
    changed = worker.rewrite(source)
    assert changed.replace("'../small_sft_uniform_rows.py'","'../small_sft_selective_schedule.py'",1) == worker.parent.rewrite(source)
    compile(changed,'uniform_worker','exec')
    assert candidate.binding.__wrapped__.__globals__['build'] is candidate.build
    parent = candidate.build()
    state = {}

    @contextmanager
    def bound(*args,**kwargs):
        yield state
    parent.binding = bound
    monkeypatch.setitem(candidate.binding.__wrapped__.__globals__,'build',lambda:parent)

    class MLP(torch.nn.Module):
        def __init__(self,config,layer):
            super().__init__()
            self.config = config
    original = MLP.__init__
    with candidate.binding(torch,SimpleNamespace(Gemma4TextMLP=MLP),resident=True):
        module = MLP(SimpleNamespace(),4)
        assert parent.schedule_layers[module] == 4
    assert MLP.__init__ is original and state['selective_schedule']['constructor_restored']
