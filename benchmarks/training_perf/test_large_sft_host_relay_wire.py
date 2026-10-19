from concurrent.futures import Future
from contextlib import contextmanager
from threading import local
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_host_relay_wire as wire
from benchmarks.training_perf import large_sft_host_relay_wire_probe as probe
from benchmarks.training_perf.test_large_sft_overlap_wire_runtime import fixture


def setup(monkeypatch):
    api,_,compiled,_=fixture();events=[];state=local()
    class Stream:
        def wait_event(self,event):
            assert event.recorded,'An unrecorded CUDA event cannot establish a dependency'
            events.append(('join',event))
    default=Stream()
    class Event:
        def __init__(self):self.recorded=False
        def record(self,stream):self.recorded=True;events.append(('record',self))
        def synchronize(self):assert self.recorded;events.append(('sync',self))
    @contextmanager
    def stream(value):
        old=getattr(state,'stream',default);state.stream=value
        try:yield
        finally:state.stream=old
    api.cuda.current_stream=lambda *args:getattr(state,'stream',default)
    api.cuda.Stream=lambda **kwargs:Stream();api.cuda.Event=Event;api.cuda.stream=stream
    api.cuda.set_device=lambda rank:events.append(('device',rank))
    api.uint8=torch.uint8
    api.empty=lambda shape,**kwargs:torch.empty(shape,dtype=kwargs['dtype'])
    monkeypatch.setattr(torch.Tensor,'is_pinned',lambda self:True)
    monkeypatch.setattr(wire.compiler,'drain',lambda value:dict(complete=True))
    group=object();submitted=[]
    class Work:
        def __init__(self,tensor,tag,receive):self.tensor,self.tag,self.receive=tensor,tag,receive
        def wait(self):
            assert self.tensor.device.type=='cpu' and self.tensor.dtype==torch.uint8
            if self.receive:self.tensor.view(torch.bfloat16).fill_(18+(self.tag%4)//2)
            events.append(('Gloo_done',self.receive,self.tag));return True
    def request(tensor,*,group,tag,src=None,dst=None):
        assert group is not None and (src is None)!=(dst is None)
        submitted.append((src is not None,tag,tensor.numel()))
        return Work(tensor,tag,src is not None)
    dist=SimpleNamespace(get_world_size=lambda:6,get_rank=lambda:2,
        get_backend=lambda value=None:'nccl' if value is None else 'gloo',
        new_group=lambda **kwargs:group,isend=request,irecv=request)
    runtime=wire.Runtime(api,dist,compiled,0)
    return runtime,events,submitted


def test_two_pass_tails_byte_payloads_tags_buffer_reuse_and_worker_retirement(monkeypatch):
    runtime,events,submitted=setup(monkeypatch)
    def compute(row,incoming):
        assert bool((incoming==18+row['document']).all())
        return incoming+row['document']+1
    for _ in range(2):result=runtime.execute(compute)
    assert result['passes']==2 and result['sends']==result['receives']==result['computes']==4
    assert [tag for receive,tag,size in submitted if receive]==[0,2,4,6]
    assert [tag for receive,tag,size in submitted if not receive]==[1,3,5,7]
    assert [size for receive,tag,size in submitted if receive]==[3*5376*2,2*5376*2]*2
    assert result['host_relay']['pinned_host_bytes']==2*1024*5376*2
    assert result['host_relay']['progress_workers_closed']
    assert runtime.send_pool is runtime.recv_pool is None
    assert not runtime.inputs and not runtime.pending_sends
    # Old pinned input is safe before it can be overwritten by Gloo again.
    second=next(i for i,e in enumerate(events) if e==('Gloo_done',True,2))
    first=next(i for i,e in enumerate(events) if e==('Gloo_done',True,0))
    assert any(e[0]=='sync' for e in events[first+1:second])
    assert wire.Runtime.message is wire.parent.Runtime.message


def test_failed_background_receive_surfaces_at_consumer(monkeypatch):
    runtime,_,_=setup(monkeypatch)
    def fail(*args,**kwargs):raise ValueError('first local receive')
    runtime.real_dist.irecv=fail
    with pytest.raises(ValueError,match='first local receive'):
        runtime.execute(lambda row,incoming:incoming)
    assert runtime.send_pool is runtime.recv_pool is None


def test_output_host_lease_cannot_be_overwritten_and_tags_are_bounded(monkeypatch):
    runtime,_,_=setup(monkeypatch)
    runtime.output_requests[0]=Future()
    with pytest.raises(AssertionError,match='Pinned output still leased'):
        runtime.isend(runtime.output_buffers[0][:,:3],dst=0)
    runtime.passes=2**31
    with pytest.raises(AssertionError):runtime.tag({'message':0})


def test_receive_wait_joins_only_after_worker_records_its_event(monkeypatch):
    runtime,events,_=setup(monkeypatch)
    event=runtime.event();future=Future();future.set_result(event)
    before=len(events);wire.Request(runtime,future,True).wait()
    assert events[before:]==[('join',event)]
    before=len(events);wire.Request(runtime,future,False).wait()
    assert events[before:]==[]


def test_canary_preserves_original_all_bits_delay_allocator_and_resource_checks():
    assert probe.run.__code__ is probe.parent.run.__code__
    assert probe.run.__globals__['transport'].Runtime is wire.Runtime
    assert probe.run.__globals__['validate_plan'] is probe.parent.parent.validate_plan
    assert probe.run.__globals__['_canary'] is probe.parent.canary
