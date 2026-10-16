"""Asymmetric frozen work must preserve uneven masked objectives and their upstream gradients."""
from concurrent.futures import ThreadPoolExecutor
import queue
import threading
import torch
import pytest
from benchmarks.training_perf.test_small_sft_util50_mlp import load


class Request:
    def __init__(self, action=lambda:None):self.action=action
    def wait(self):return self.action()


class Transport:
    def __init__(self):self.channels={};self.lock=threading.Lock()
    def channel(self,src,dst):
        with self.lock:return self.channels.setdefault((src,dst),queue.Queue())


class Dist:
    def __init__(self,transport,rank):self.transport,self.rank=transport,rank
    def new_group(self,**kwargs):return tuple(kwargs['ranks'])
    def isend(self,tensor,*,dst,group):
        self.transport.channel(self.rank,dst).put(tensor.detach().clone());return Request()
    def irecv(self,tensor,*,src,group):
        def received():
            value=self.transport.channel(src,self.rank).get(timeout=5)
            with torch.no_grad():tensor.copy_(value)
        return Request(received)


@pytest.mark.parametrize('provider',['small_sft_util50_peer_mlp.py','small_sft_util50_peer_remote_first.py'])
def test_asymmetric_rows_preserve_weighted_objective_and_complete_input_vjp(provider):
    module=load(provider);transport=Transport()
    peers={r:module.PeerMLP(torch,Dist(transport,r),r,3) for r in (0,2)}
    torch.manual_seed(40);weight=torch.randn(7,5,dtype=torch.float64);down=torch.randn(5,7,dtype=torch.float64)
    inputs={r:torch.randn(1,n,5,dtype=torch.float64,requires_grad=True) for r,n in [(0,11),(2,14)]}
    gradients={r:torch.zeros_like(x) for r,x in inputs.items()}
    gradients[0][:,-2:]=torch.randn(1,2,5,dtype=torch.float64)/7
    gradients[2][:,-5:]=torch.randn(1,5,5,dtype=torch.float64)/7
    token=object()
    def forward(_,x):return torch.nn.functional.linear(torch.tanh(torch.nn.functional.linear(x,weight)),down)
    def backward(_,x,g):
        with torch.enable_grad():
            z=x.detach().requires_grad_(True);return torch.autograd.grad(forward(None,z),z,g)[0]
    expected_y={r:forward(None,x) for r,x in inputs.items()}
    expected_dx={r:torch.autograd.grad(expected_y[r],inputs[r],gradients[r])[0] for r in inputs}
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures={r:executor.submit(peers[r].forward,token,inputs[r],forward) for r in inputs}
        actual_y={r:f.result(timeout=8) for r,f in futures.items()}
        futures={r:executor.submit(peers[r].backward,token,inputs[r],gradients[r],backward) for r in inputs}
        actual_dx={r:f.result(timeout=8) for r,f in futures.items()}
    for r in inputs:
        torch.testing.assert_close(actual_y[r],expected_y[r],rtol=1e-13,atol=1e-13)
        torch.testing.assert_close(actual_dx[r],expected_dx[r],rtol=1e-13,atol=1e-13)
        assert peers[r].receipt()['bytes']==0
    # This is the shared upstream linear parameter's globally weighted VJP.
    expected=sum(inputs[r].flatten(0,1).T@expected_dx[r].flatten(0,1) for r in inputs)
    actual=sum(inputs[r].flatten(0,1).T@actual_dx[r].flatten(0,1) for r in inputs)
    torch.testing.assert_close(actual,expected,rtol=1e-13,atol=1e-13)
    assert peers[0].saved==peers[0].reused==1 and peers[2].saved==0
