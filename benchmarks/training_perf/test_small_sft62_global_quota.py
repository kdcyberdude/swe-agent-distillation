"""Actual natural-document transport with both quotas, two updates and retained banks."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import torch

import small_sft62_global_quota_cache as candidate
from benchmarks.training_perf.test_small_sft_util50_peer import Dist,Transport

HERE = Path(__file__).parent


def test_all35layer_quotas_twice_preserve_full_outputs_and_weighted_input_gradients():
    parent = candidate.build()
    bank = parent.load(HERE/'research/small_sft_util50_bank12_binding.py','global_quota')
    wire = Transport();peers = {}
    for rank in (0,2):
        core = bank.base.load(HERE/'research/small_sft_util50_peer_bank.py','quota_core'+str(rank))
        peers[rank] = core.PeerMLP(torch,Dist(wire,rank),rank,8192)
    config = SimpleNamespace(num_hidden_layers=35,
        layer_types=['full_attention' if i%5==4 else 'sliding_attention' for i in range(35)])
    modules = [torch.nn.Module() for _ in range(35)]
    for i,module in enumerate(modules):module.config=config;parent.schedule_layers[module]=i
    generator = torch.Generator().manual_seed(919)
    weight = torch.randn(5,5,generator=generator,dtype=torch.float64)
    def forward(module,x):return x@weight
    def backward(module,x,g):return g@weight.T
    with ThreadPoolExecutor(max_workers=2) as pool:
        for _ in range(2):
            xs = {r:torch.randn(1,n,5,generator=generator,dtype=torch.float64) for r,n in [(0,32140),(2,32212)]}
            gs = {r:torch.zeros_like(x) for r,x in xs.items()}
            for rank,count in [(0,436),(2,47)]:
                gs[rank][:,-count:] = torch.randn(1,count,5,generator=generator,dtype=torch.float64)/2027
            for module in modules:
                pending = {r:pool.submit(peers[r].forward,module,x,forward) for r,x in xs.items()}
                for r,future in pending.items():torch.testing.assert_close(future.result(timeout=12),forward(module,xs[r]),rtol=1e-13,atol=1e-13)
            for module in reversed(modules):
                pending = {r:pool.submit(peers[r].backward,module,x,gs[r],backward) for r,x in xs.items()}
                for r,future in pending.items():torch.testing.assert_close(future.result(timeout=12),backward(module,xs[r],gs[r]),rtol=1e-13,atol=1e-13)
    for peer in peers.values():
        proof = peer.receipt()
        assert proof['bytes']==0 and proof['forwards']==proof['backwards']==70
        assert proof['layer_rows']=={i:(16384 if i%5==4 else 12288) for i in range(35)}
        assert proof['quota_calls']=={phase:{i:2 for i in range(35)} for phase in ['forward','backward']}
        assert set(peer.send_workspaces)=={12288,16384}
        if peer.source:assert set(peer.receive_workspaces)=={12288,16384}
        else:assert len(peer.banks)==35 and proof['input_bank_bytes']<=2*2**30
