from collections import deque
from contextlib import contextmanager
from types import SimpleNamespace

import torch
import pytest

from benchmarks.training_perf import large_sft_decode_prefetch as prefetch


class CUDA:
    """Adversarial asynchronous executor: only dependencies order GPU work."""
    def __init__(self):
        self.nodes=[];self.active=self.Stream()

    def enqueue(self,action=lambda:None,dependencies=()):
        tail=self.active.tail
        self.nodes.append((action,tuple(dependencies)+(() if tail is None else (tail,))))
        self.active.tail=len(self.nodes)-1
        return self.active.tail

    def finish(self,node):
        if node is None:return
        action,dependencies=self.nodes[node]
        if action is None:return
        # Reverse dependency visitation tries to expose an unprotected reuse.
        for parent in reversed(dependencies):self.finish(parent)
        action();self.nodes[node]=(None,dependencies)

    def current_stream(self):return self.active

    def Stream(self):
        cuda=self
        class Stream:
            tail=None
            def wait_event(self,event):
                with cuda.stream(self):cuda.enqueue(dependencies=() if event.node is None else (event.node,))
            def wait_stream(self,other):
                with cuda.stream(self):cuda.enqueue(dependencies=() if other.tail is None else (other.tail,))
            def synchronize(self):cuda.finish(self.tail)
        return Stream()

    def Event(self):
        cuda=self
        class Event:
            node=None
            def record(self):self.node=cuda.enqueue()
            def query(self):return self.node is not None and cuda.nodes[self.node][0] is None
        return Event()

    @contextmanager
    def stream(self,stream):
        previous=self.active;self.active=stream
        try:yield
        finally:self.active=previous


def test_two_slots_remain_correct_with_queued_reuse_and_sequence_boundaries():
    cuda=CUDA();proxy=SimpleNamespace(cuda=cuda)
    buffers=[torch.empty(12) for _ in range(2)]
    def decode(item,weight):cuda.enqueue(lambda:weight.fill_(item['value']))
    def matmul(item,weight):
        result=torch.empty(1)
        cuda.enqueue(lambda:result.copy_(weight.sum()))
        return result
    ring=prefetch.Ring(proxy,buffers,decode,matmul)
    results=[]
    for overlap in (True,True,False,True):
        items=[dict(shape=(2,3) if i%3 else (3,4),value=i+1) for i in range(13)]
        results.append((items,ring.run(items,overlap=overlap,keep=True)))
    ring.close()
    for items,values in results:
        assert [float(value) for value in values]==[item['value']*item['shape'][0]*item['shape'][1] for item in items]
    assert sum(buffer.numel() for buffer in ring.buffers)==24


def test_output_allocation_is_the_only_decoder_kernel_change():
    changed=prefetch.source()
    assert 'weight=output' in changed and 'torch.empty' not in changed
    assert prefetch.decode_into.__globals__['_decode'] is prefetch.decoder._decode
    assert 'packed.shape==(k//16,group_n*2)' in changed
    assert 'offset+n<=group_n' in changed


def test_probe_rejects_resource_or_precision_gate_expansion_before_GPU(monkeypatch):
    from benchmarks.training_perf import large_sft_decode_prefetch_probe as probe
    monkeypatch.setattr(probe.parent.prepare,'identity',lambda record:record)
    plan=dict(physical_gpu=3,captures=[f'/capture/rank2.cycle0.{name}.json' for name in probe.ORDER],
        packet_rows=1024,worker_seconds=180,GPU_cap_bytes=8*2**30,host_bound_GiB=8,updates=0,
        policy=probe.parent.gates.parent.POLICY,minimum_sequence_speedup=1.05,timing_rotations=7,sequences_per_sample=8,
        checkpoint_identity=dict(stat=[1,2,3,4]),source_sha256={})
    assert probe.validate_plan(plan) is plan
    for key,value in (('physical_gpu',6),('packet_rows',2048),('worker_seconds',181),('GPU_cap_bytes',9*2**30),
        ('updates',1),('policy',{}),('minimum_sequence_speedup',1.001)):
        with pytest.raises(AssertionError):probe.validate_plan({**plan,key:value})
