from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
import torch

from benchmarks.training_perf import large_sft_mlp_replay_peer as candidate
from benchmarks.training_perf.test_large_sft_mlp_peer import setup as original_setup


def setup():
    originals,inputs,incoming,operation,queues = original_setup()
    State = candidate.build(torch)
    states = {rank:State(rank=rank,peer=value.peer,sender=value.sender,group=value.group,
        tokens=value.tokens,peer_tokens=value.peer_tokens,dist=value.dist,cuda=value.cuda)
        for rank,value in originals.items()}
    return states,inputs,incoming,operation,queues


def test_native_first_forward_has_no_transport_and_replay_gradients_keep_row_order():
    states,inputs,incoming,original,queues = setup()
    barrier = Barrier(2)
    def member(rank):
        state = states[rank]
        for _ in range(2):
            x = inputs[rank].detach().requires_grad_()
            baseline = original(x)
            expected, = torch.autograd.grad(baseline,x,incoming[rank])
            with torch.no_grad():first = state.forward(inputs[rank],original,recompute=False)
            assert torch.equal(first,baseline) and state.active is None
            barrier.wait(timeout=15)
            assert all(queue.empty() for queue in queues.values())
            barrier.wait(timeout=15)
            x = inputs[rank].detach().requires_grad_()
            replay = state.forward(x,original,recompute=True)
            actual, = torch.autograd.grad(replay,x,incoming[rank])
            assert torch.equal(replay,baseline) and torch.equal(actual,expected)
            barrier.wait(timeout=15)
        state.close()
        assert state.stats['forward_calls'] == 0
        assert state.stats['native_forward_calls'] == state.stats['replay_calls'] == state.stats['backward_calls'] == 2
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(member,rank) for rank in (0,2)]
        for future in futures:future.result(timeout=30)
    assert all(queue.empty() for queue in queues.values())
    assert all(state.stats['closed'] and not state.retired for state in states.values())


def test_native_first_input_mutation_rejected_and_retained(monkeypatch):
    states,inputs,_,original,_ = setup()
    monkeypatch.setattr(candidate,'FAILED_STATES',[])
    def mutate(value):
        value.add_(1)
        return original(value)
    with torch.no_grad(),pytest.raises(AssertionError,match='input mutated'):
        states[2].forward(inputs[2],mutate,recompute=False)
    assert states[2].stats['failed'] and candidate.FAILED_STATES == [states[2]]


def test_pending_transport_event_finishes_before_releasing_large_storage_views():
    states,inputs,_,_,_ = setup()
    state = states[2]
    references = [inputs[2][:,:6144]]
    observations = []
    class Event:
        def __init__(self):self.done = False
        def record(self):pass
        def query(self):return self.done
        def synchronize(self):
            observations.append(len(references))
            self.done = True
    state.cuda.Event = Event
    frame = dict(references=references,works=[])
    state.complete(frame)
    assert observations == [1] and not references and not state.retired
    assert state.stats['transport_retire_fences'] == state.stats['completed_frames'] == 1
