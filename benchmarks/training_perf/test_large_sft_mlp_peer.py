from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_mlp_peer as peer


class Work:
    def __init__(self,action=lambda:None):self.action = action
    def wait(self):
        self.action()
        self.action = lambda:None


def setup():
    queues = {(0,2):Queue(),(2,0):Queue()}
    def dist(rank):
        def send(value,*,dst,group):
            queues[rank,dst].put(value.detach().clone())
            return Work()
        def recv(value,*,src,group):
            def copy():value.copy_(queues[src,rank].get(timeout=15))
            return Work(copy)
        return SimpleNamespace(isend=send,irecv=recv)
    class Event:
        def record(self):pass
        def query(self):return True
    cuda = SimpleNamespace(Event=Event,synchronize=lambda:None)
    State = peer.build(torch)
    states = {rank:State(rank=rank,peer=2 if rank == 0 else 0,sender=rank == 2,
        group=None,tokens=32140 if rank == 0 else 32212,
        peer_tokens=32212 if rank == 0 else 32140,dist=dist(rank),cuda=cuda) for rank in (0,2)}
    def original(x):
        def tile(part):
            gate = torch.nn.functional.gelu(part@wg.T,approximate='tanh')
            return (gate*(part@wu.T))@wd.T
        return torch.cat([tile(part) for part in x.split(1024,dim=1)],dim=1)
    generator = torch.Generator().manual_seed(11)
    wg = torch.randn((8,4),generator=generator,dtype=torch.bfloat16)*.1
    wu = torch.randn((8,4),generator=generator,dtype=torch.bfloat16)*.1
    wd = torch.randn((4,8),generator=generator,dtype=torch.bfloat16)*.1
    inputs = {rank:torch.randn((1,state.tokens,4),generator=generator,dtype=torch.bfloat16)
        for rank,state in states.items()}
    incoming = {rank:torch.randn(value.shape,generator=generator,dtype=torch.bfloat16)
        for rank,value in inputs.items()}
    return states,inputs,incoming,original,queues


def test_two_documents_forward_replay_and_backward_are_independent():
    states,inputs,incoming,original,queues = setup()
    def member(rank):
        state,x = states[rank],inputs[rank]
        control_x = x.detach().requires_grad_()
        control_y = original(control_x)
        control_gx, = torch.autograd.grad(control_y,control_x,incoming[rank])
        with torch.no_grad():first = state.forward(x,original,recompute=False)
        assert torch.equal(first,control_y)
        x = x.detach().requires_grad_()
        replay = state.forward(x,original,recompute=True)
        actual_gx, = torch.autograd.grad(replay,x,incoming[rank])
        assert torch.equal(replay,control_y)
        assert torch.equal(actual_gx,control_gx)
        state.close()
        assert state.stats['completed_frames'] == 2
        assert state.stats['forward_calls'] == state.stats['replay_calls'] == state.stats['backward_calls'] == 1
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(member,rank) for rank in (0,2)]
        for future in futures:future.result(timeout=30)
    assert all(queue.empty() for queue in queues.values())
    assert all(state.stats['closed'] and not state.retired and state.active is None for state in states.values())


def test_mutated_sender_input_rejected_and_scope_restores(monkeypatch):
    states,inputs,incoming,original,queues = setup()
    monkeypatch.setattr(peer,'REPORTS',[])
    monkeypatch.setattr(peer,'FAILED_STATES',[])
    def member(rank):
        state = states[rank]
        x = inputs[rank].detach().requires_grad_()
        output = state.forward(x,original,recompute=True)
        if rank == 2:
            with torch.no_grad():x.add_(1)
            with pytest.raises(AssertionError,match='input mutated'):
                torch.autograd.grad(output,x,incoming[rank])
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(member,rank) for rank in (0,2)]
        for future in futures:future.result(timeout=30)
    module = SimpleNamespace(forward=original,parameters=lambda:[])
    policy = SimpleNamespace(text_model=SimpleNamespace(layers=[SimpleNamespace(mlp=module)]))
    with pytest.raises(RuntimeError,match='retain'):
        with peer.binding(policy,torch,None,states[2]):raise RuntimeError('retain')
    assert module.forward is original and peer.FAILED_STATES == [states[2]]
    assert states[2].active is not None and peer.REPORTS[0]['failed']
