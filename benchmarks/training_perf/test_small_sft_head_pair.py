"""Two-rank async ownership, head order, weighted gradients and retained output."""
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf.small_sft_head_pair import HeadPair


class Network:
    def __init__(self):
        self.queues={(a,b):Queue() for a,b in ((0,2),(2,0))}

    def endpoint(self,rank):
        def send(tensor,*,dst,group):
            done=Event();self.queues[rank,dst].put((tensor,done))
            def wait():
                if not done.wait(5):raise RuntimeError('Unconsumed send')
            return SimpleNamespace(wait=wait)
        def receive(tensor,*,src,group):
            def wait():
                original,done=self.queues[src,rank].get(timeout=5)
                assert tensor.shape==original.shape and tensor.dtype==original.dtype
                tensor.copy_(original);done.set()
            return SimpleNamespace(wait=wait)
        return SimpleNamespace(isend=send,irecv=receive)


def provider():
    def forward(q,k,v):
        return q+k*2+v*4,q.float().sum(-1).transpose(1,2)
    def backward(g,q,k,v,y,lse):
        return tuple((g*x).to(q.dtype).transpose(1,2).contiguous().transpose(1,2) for x in (1.,2.,4.))
    return SimpleNamespace(forward=forward,backward=backward)


def test_async_pair_preserves_two_documents_and_all_head_bytes():
    network=Network();base=provider()
    pairs={r:HeadPair(torch,network.endpoint(r),object(),r,base,provider()) for r in (0,2)}
    retained=[]
    for iteration in range(3):
        operands={}
        for rank in (0,2):
            q=(torch.arange(1*9*8*4).reshape(1,9,8,4)+(rank+iteration)*31).to(torch.bfloat16)/256
            k,v=(q[:,:,:1].clone()+x for x in (1.,2.))
            k,v=[x.expand_as(q) for x in (k,v)]
            # Distinct document weights catch using the receiver's gradient
            # for its peer or introducing a second distributed loss scaling.
            g=torch.full_like(q,(rank+1)*(iteration+1)/128)
            operands[rank]=(q,k,v,g)
        def run(rank):
            q,k,v,g=operands[rank]
            y,lse=pairs[rank].forward(q,k,v)
            with pytest.raises(RuntimeError,match='not consumed'):
                pairs[rank].forward(q,k,v)
            gradients=pairs[rank].backward(g,q,k,v,y,lse)
            return y,lse,gradients
        with ThreadPoolExecutor(2) as workers:
            futures={r:workers.submit(run,r) for r in (0,2)}
            results={r:f.result(timeout=10) for r,f in futures.items()}
        for rank,(y,lse,gradients) in results.items():
            q,k,v,g=operands[rank];expected_y,expected_lse=base.forward(q,k,v)
            assert torch.equal(y,expected_y) and torch.equal(lse,expected_lse)
            expected=base.backward(g,q,k,v,expected_y,expected_lse)
            for actual,wanted in zip(gradients,expected):
                assert actual.shape==q.shape and actual.dtype==torch.bfloat16
                assert actual.stride()==wanted.stride()
                assert torch.equal(actual.view(torch.uint8),wanted.view(torch.uint8))
            assert not pairs[rank].active and pairs[rank].context is None
            retained.extend((value,value.clone()) for value in (y,lse,*gradients))
        assert all(torch.equal(a,b) for a,b in retained)
    assert all(q.empty() for q in network.queues.values())
