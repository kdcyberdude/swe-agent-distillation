from contextlib import contextmanager
from types import SimpleNamespace
import pytest

from benchmarks.training_perf import large_sft_marlin_resource_probe as probe


def test_finite_holder_joins_both_streams_and_preserves_operation_result():
    calls=[];value=object();counter=iter(range(4))
    class Event:
        def __init__(self,**kwargs):self.id=next(counter)
        def record(self):calls.append(('record',self.id))
        def synchronize(self):calls.append(('join',self.id))
        def elapsed_time(self,other):return {(2,3):20,(2,0):1,(2,1):5,(0,1):4}[self.id,other.id]
    @contextmanager
    def stream(s):calls.append(('stream',s));yield
    torch=SimpleNamespace(cuda=SimpleNamespace(Event=Event,stream=stream,
        _sleep=lambda n:calls.append(('sleep',n)),current_stream=lambda:SimpleNamespace(wait_event=lambda e:calls.append(('wait',e.id)))))
    result,ms,witness=probe.measure(torch,lambda:value,'holder',True,60_000_000,pause=lambda s:calls.append(('host_delay',s)))
    assert result is value and ms==4 and witness['holder_ms']==20
    assert calls.index(('sleep',60_000_000))<calls.index(('record',0))<calls.index(('join',1))<calls.index(('join',3))
    assert ('wait',2) in calls


def test_resource_admission_excludes_GPU6_and_unbounded_work():
    plan=dict(physical_gpu=3,layer=20,rows=1024,pairs=12,sleep_cycles=60_000_000,worker_seconds=180,GPU_UUIDs=list(range(6)))
    assert probe.validate_plan(plan) is plan
    for key,value in (('physical_gpu',6),('pairs',13),('rows',32768),('sleep_cycles',0),('worker_seconds',181)):
        with pytest.raises(AssertionError):probe.validate_plan({**plan,key:value})
