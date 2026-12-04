"""A larger row quota returns every document's weighted frozen input VJP."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import small_sft62_R14_cache as candidate
import small_sft62_R14_model as model
import small_sft62_R14_bracket as bracket
from benchmarks.training_perf.test_small_sft_util50_peer import Dist,Transport

HERE = Path(__file__).parent


def test_real_provider_and_only_row_quota_source_change():
    parent = candidate.build()
    bank = parent.load(HERE/'research/small_sft_util50_bank12_binding.py','R14_contract')
    bank.original_load = lambda p,n:SimpleNamespace(PeerMLP=lambda *args:args)
    peer = bank.base.load(HERE/'research/small_sft_util50_peer_bank.py','R14_contract_peer')
    for rank in range(6): assert peer.PeerMLP('torch','dist',rank,8192)==('torch','dist',rank,14336)
    with pytest.raises(AssertionError): peer.PeerMLP('torch','dist',2,12288)
    assert 35*14336*1536*2 <= 2*2**30
    original = (HERE/'small_sft_forward_cache_run.py').read_text()
    assert model.rewrite(original).replace("'../small_sft62_R14_cache.py'","'../small_sft_compressed_mlp_scratch_cache.py'",1)==model.parent.rewrite(original)
    compile(model.source(),'R14_model','exec');compile(bracket.source(),'R14_bracket','exec')
    assert callable(parent._configure_math)


@pytest.mark.parametrize('layer',[3,4])
def test_actual_14336_row_transport_twice_preserves_outputs_and_weighted_gradients(layer):
    parent = candidate.build()
    bank = parent.load(HERE/'research/small_sft_util50_bank12_binding.py','R14_actual')
    wire = Transport()
    peers = {}
    for rank in (0,2):
        core = bank.base.load(HERE/'research/small_sft_util50_peer_bank.py','R14_actual_core'+str(rank))
        peers[rank] = core.PeerMLP(torch,Dist(wire,rank),rank,8192)
    token = torch.nn.Module()
    token.config = SimpleNamespace(layer_types=['full_attention' if i%5==4 else 'sliding_attention' for i in range(35)])
    parent.schedule_layers[token] = layer
    generator = torch.Generator().manual_seed(762)
    weight = torch.randn(7,5,generator=generator,dtype=torch.float64)
    down = torch.randn(5,7,generator=generator,dtype=torch.float64)
    def forward(_,x): return torch.nn.functional.linear(torch.tanh(torch.nn.functional.linear(x,weight)),down)
    def backward(_,x,g):
        with torch.enable_grad():
            leaf = x.detach().requires_grad_()
            return torch.autograd.grad(forward(None,leaf),leaf,g)[0]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for _ in range(2):
            xs = {r:torch.randn(1,n,5,generator=generator,dtype=torch.float64) for r,n in [(0,32140),(2,32212)]}
            gs = {r:torch.zeros_like(x) for r,x in xs.items()}
            for rank,count in [(0,436),(2,47)]:gs[rank][:,-count:]=torch.randn(1,count,5,generator=generator,dtype=torch.float64)/2027
            expected = {r:(forward(token,x),backward(token,x,gs[r])) for r,x in xs.items()}
            pending = {r:pool.submit(peers[r].forward,token,x,forward) for r,x in xs.items()}
            ys = {r:f.result(timeout=12) for r,f in pending.items()}
            pending = {r:pool.submit(peers[r].backward,token,x,gs[r],backward) for r,x in xs.items()}
            dxs = {r:f.result(timeout=12) for r,f in pending.items()}
            for r in xs:
                torch.testing.assert_close(ys[r],expected[r][0],rtol=1e-13,atol=1e-13)
                torch.testing.assert_close(dxs[r],expected[r][1],rtol=1e-13,atol=1e-13)
    assert all(p.receipt()['rows']==14336 and p.receipt()['bytes']==0 for p in peers.values())
