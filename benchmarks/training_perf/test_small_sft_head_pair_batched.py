"""Reuse full async ownership/weighted-head/stride checks through batched ops."""
from types import SimpleNamespace

from benchmarks.training_perf import test_small_sft_head_pair as original_test
from benchmarks.training_perf import small_sft_head_pair_batched as candidate


def test_singleton_batch_preserves_full_async_protocol(monkeypatch):
    original=original_test.Network.endpoint
    calls=[]

    def endpoint(network,rank):
        dist=original(network,rank)
        def operation(fn,tensor,peer,group):
            assert fn in (dist.isend,dist.irecv)
            return SimpleNamespace(fn=fn,tensor=tensor,peer=peer,group=group)
        def batch(ops):
            assert len(ops)==1
            op=ops[0];sending=op.fn is dist.isend
            calls.append((rank,'send' if sending else 'recv',op.peer))
            return [op.fn(op.tensor,group=op.group,**{('dst' if sending else 'src'):op.peer})]
        dist.P2POp=operation;dist.batch_isend_irecv=batch
        return dist
    monkeypatch.setattr(original_test.Network,'endpoint',endpoint)
    monkeypatch.setattr(original_test,'HeadPair',candidate.HeadPair)
    assert candidate.HeadPair.forward is candidate.Original.forward
    assert candidate.HeadPair.backward is candidate.Original.backward
    original_test.test_async_pair_preserves_two_documents_and_all_head_bytes()
    # Five matching messages in each direction per full iteration:
    # QKV, output, LSE, incoming gradient, and three-gradient packet.
    assert len(calls)==3*5*2
    assert all(peer==(0 if rank==2 else 2) for rank,_,peer in calls)
