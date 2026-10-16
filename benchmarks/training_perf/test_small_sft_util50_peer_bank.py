"""Persistent peer buffers must not change a later document's output or weighted VJP."""
from concurrent.futures import ThreadPoolExecutor
import torch
from benchmarks.training_perf.test_small_sft_util50_mlp import load
from benchmarks.training_perf.test_small_sft_util50_peer import Transport,Dist


def test_changed_inputs_reuse_receive_buffers_without_aliasing_returned_values():
    module=load('small_sft_util50_peer_bank.py');transport=Transport()
    peers={r:module.PeerMLP(torch,Dist(transport,r),r,3)for r in (0,2)}
    torch.manual_seed(40);w=torch.randn(7,5,dtype=torch.float64);down=torch.randn(5,7,dtype=torch.float64)
    token=object();previous=[]
    def forward(_,x):return torch.nn.functional.linear(torch.tanh(torch.nn.functional.linear(x,w)),down)
    def backward(_,x,g):
        with torch.enable_grad():
            value=x.detach().requires_grad_(True)
            return torch.autograd.grad(forward(None,value),value,g)[0]
    with ThreadPoolExecutor(max_workers=2)as pool:
        for step in range(3):
            x={r:torch.randn(1,n,5,dtype=w.dtype,requires_grad=True)for r,n in [(0,11),(2,14)]}
            g={r:torch.zeros_like(v)for r,v in x.items()}
            for r,n in [(0,2),(2,5)]:g[r][:,-n:]=torch.randn(1,n,5,dtype=w.dtype)/7
            expected_y={r:forward(None,v)for r,v in x.items()};expected_dx={r:backward(None,x[r],g[r])for r in x}
            futures={r:pool.submit(peers[r].forward,token,x[r],forward)for r in x};ys={r:f.result(timeout=8)for r,f in futures.items()}
            futures={r:pool.submit(peers[r].backward,token,x[r],g[r],backward)for r in x};dxs={r:f.result(timeout=8)for r,f in futures.items()}
            for r in x:
                torch.testing.assert_close(ys[r],expected_y[r],rtol=1e-13,atol=1e-13)
                torch.testing.assert_close(dxs[r],expected_dx[r],rtol=1e-13,atol=1e-13)
                previous.append((ys[r],ys[r].detach().clone(),dxs[r],dxs[r].clone()))
            for y,reference,dx,gradient in previous:
                assert torch.equal(y,reference)and torch.equal(dx,gradient)
    assert peers[0].receipt()['input_bank_count']==1 and peers[2].receipt()['input_bank_count']==0
    assert all(p.workspace is not None and p.receipt()['bytes']==0 for p in peers.values())
