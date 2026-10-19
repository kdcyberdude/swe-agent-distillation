"""Three physical roles and unequal-T packets; arithmetic is the original code."""
from concurrent.futures import ThreadPoolExecutor
import inspect
from queue import Queue
from threading import Lock
from types import SimpleNamespace

import pytest
import torch

import small_sft_head_pair_cohort as candidate
import small_sft_head_pair_cohort_probe as probe


@pytest.mark.parametrize('receiver,source', candidate.PAIRS)
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float64])
def test_three_passes_different_documents_keep_full_native_results(monkeypatch, receiver, source, dtype):
    queues, packets, lock = {}, [], Lock()
    def mailbox(src, dst, sequence):
        with lock:return queues.setdefault((src,dst,sequence), Queue())
    class Wire:
        def __init__(self, *args, device, peer, capacity, runtime):
            assert capacity == 128*2**20
            self.rank,self.peer,self.sent,self.received,self.closed = device,peer,0,0,False
            self.pool = ThreadPoolExecutor(max_workers=1)
        def send(self, value):
            sequence = self.sent
            self.sent += 1
            packets.append((self.rank,self.peer,sequence,tuple(value.shape)))
            mailbox(self.rank,self.peer,sequence).put(value.clone())
            return SimpleNamespace(wait=lambda:True)
        def receive(self, value):
            sequence = self.received
            self.received += 1
            def receive():
                payload = mailbox(self.peer,self.rank,sequence).get(timeout=5)
                assert payload.shape == value.shape and payload.dtype == value.dtype
                value.copy_(payload)
                return True
            return SimpleNamespace(wait=self.pool.submit(receive).result)
        def close(self):self.pool.shutdown(wait=True);self.closed=True
        def receipt(self):return dict(progress_workers_closed=self.closed)
    monkeypatch.setattr(candidate, 'Wire', Wire)
    monkeypatch.setattr(candidate, 'Runtime', lambda path:path)
    class Math:
        def forward(self, q, k, v):return q+2*k+3*v, q.float().sum(-1).transpose(1,2).contiguous()
        def backward(self, g, *args):return g.clone(), g*2, g*3
    lengths = {receiver:7+receiver,source:14+source}
    torch.manual_seed(285)
    inputs = {rank:(torch.randn(1,lengths[rank],8,4,dtype=dtype),
                    *[torch.randn(1,lengths[rank],1,4,dtype=dtype).expand(1,lengths[rank],8,4) for _ in range(2)])
              for rank in (receiver,source)}
    dist = SimpleNamespace(get_backend=lambda:'nccl')
    pairs = {rank:candidate.HeadPair(torch,dist,object(),rank,Math(),Math(),peer_length=lengths[candidate.PARTNERS[rank]],
                                    host_group=object(),close_group=object(),cudart='unused') for rank in (receiver,source)}
    def run(rank):
        pair = pairs[rank]
        assert pair.source == (rank == source) and pair.peer == candidate.PARTNERS[rank]
        q,k,v = inputs[rank]
        for step in range(3):
            incoming = torch.zeros_like(q)
            incoming[:,-(step+1):] = 1+rank
            y,lse = pair.forward(q,k,v)
            gradients = pair.backward(incoming,q,k,v,y,lse)
            assert torch.equal(y,q+2*k+3*v) and torch.equal(lse,q.float().sum(-1).transpose(1,2))
            assert all(torch.equal(a,b) for a,b in zip(gradients,(incoming,incoming*2,incoming*3)))
            if rank == source:assert all(value.transpose(1,2).is_contiguous() for value in gradients)
        pair.close()
        assert not pair.active and pair.context is None and pair.receipt()['progress_workers_closed']
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(run,(receiver,source)))
    finally:
        for pair in pairs.values():
            if not pair.wire.closed:pair.close()
    assert [shape for src,dst,seq,shape in packets if src == source] == [(3,1,lengths[source],1,4),(1,lengths[source],1,4)]*3
    assert not torch.cuda.is_initialized()


def test_source_guards_and_probe_compile_with_global_six_maxima():
    assert 'self.source' in candidate.original_source(inspect.getsource(candidate.native.HeadPair))
    assert 'self.peer_length' in candidate.own_first_source(inspect.getsource(candidate.host.HeadPair))
    with pytest.raises(AssertionError):candidate.original_source(inspect.getsource(candidate.native.HeadPair).replace('if self.rank==2:', 'if self.rank == 2:'))
    source = probe.rewrite(inspect.getsource(probe.parent.host.parent.main))
    compile(source,'actual-cohort-probe','exec')
    assert 'global_six_max_wall_seconds=global_joint' in source and 'all_ranks=[None]*6' in source
    assert 'peer_length=peer_metadata' in source and 'rank not in (0,2)' not in source
    assert "pair.wire.buffers.allocated_peak<=12*2**30" in source
