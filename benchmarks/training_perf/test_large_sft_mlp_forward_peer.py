from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from benchmarks.training_perf import large_sft_mlp_forward_peer as candidate
from benchmarks.training_perf.test_large_sft_mlp_peer import setup as original_setup


def setup():
    originals,inputs,incoming,operation,queues = original_setup()
    State = candidate.build(torch)
    states = {rank:State(rank=rank,peer=value.peer,sender=value.sender,group=value.group,
        tokens=value.tokens,peer_tokens=value.peer_tokens,dist=value.dist,cuda=value.cuda)
        for rank,value in originals.items()}
    return states,inputs,incoming,operation,queues


def test_two_natural_documents_keep_all_replay_and_gradient_work_local():
    states,inputs,incoming,original,queues = setup()
    def member(rank):
        state = states[rank]
        for _ in range(2):
            x = inputs[rank].detach().requires_grad_()
            baseline = original(x)
            expected, = torch.autograd.grad(baseline,x,incoming[rank])
            with torch.no_grad():first = state.forward(inputs[rank],original,recompute=False)
            assert torch.equal(first,baseline)
            x = inputs[rank].detach().requires_grad_()
            replay = state.forward(x,original,recompute=True)
            actual, = torch.autograd.grad(replay,x,incoming[rank])
            assert torch.equal(replay,baseline) and torch.equal(actual,expected)
        state.close()
        assert state.stats['forward_calls'] == state.stats['native_replay_calls'] == 2
        assert state.stats['replay_calls'] == state.stats['backward_calls'] == 0
        assert state.stats['rows'] == 14336
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(member,rank) for rank in (0,2)]
        for future in futures:future.result(timeout=30)
    assert all(queue.empty() for queue in queues.values())
    assert all(state.stats['closed'] and not state.retired for state in states.values())


def test_first_forward_input_mutation_is_rejected_and_retained(monkeypatch):
    states,inputs,_,original,_ = setup()
    monkeypatch.setattr(candidate,'FAILED_STATES',[])
    def member(rank):
        def mutate(value):
            if rank == 2:value.add_(1)
            return original(value)
        with torch.no_grad():
            if rank == 2:
                with pytest.raises(AssertionError,match='input mutated'):states[rank].forward(inputs[rank],mutate,recompute=False)
            else:states[rank].forward(inputs[rank],original,recompute=False)
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(member,rank) for rank in (0,2)]
        for future in futures:future.result(timeout=30)
    assert states[2].stats['failed'] and candidate.FAILED_STATES == [states[2]]
