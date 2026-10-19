from types import SimpleNamespace
import pytest

from benchmarks.training_perf import large_sft_current_layer_profile as profile


def test_identical_training_worker_and_native_transport_cache_bindings():
    assert profile._worker.__code__ is profile.parent._worker.__code__
    assert profile.rank_main.__code__ is profile.parent.rank_main.__code__
    assert profile.rank_main.__globals__['_worker'] is profile._worker
    assert profile._worker.__globals__['_record_stage_profile'] is profile.record_profile
    assert profile.make_execution.__code__ is profile.parent.make_execution.__code__
    assert profile.make_execution.__globals__['training'].Overlap is profile.Overlap
    assert profile._worker.__globals__['_make_execution'] is profile.make_execution


def test_event_lifecycle_for_all_packets_with_argument_and_result_identity():
    calls=[]
    class Event:
        def __init__(self,**kwargs):assert kwargs==dict(enable_timing=True);self.ready=False
        def record(self):calls.append('event');self.ready=True
        def query(self):return self.ready
        def elapsed_time(self,last):assert self.ready and last.ready;return 2.5
    class Layer:
        index=21
        def forward(self,*args,**kwargs):calls.append(('forward',args,kwargs));return result
        def backward(self,*args,**kwargs):calls.append(('backward',args,kwargs));return result
    result=object();layer=Layer();original=layer.forward
    timing=profile.Timings(SimpleNamespace(cuda=SimpleNamespace(Event=Event)),[SimpleNamespace(layers=[layer])])
    assert layer.forward(1,flag=2) is result and calls==[('forward',(1,),dict(flag=2))]
    for phase in ('forward','backward'):
        for document in range(6):
            for start in range(0,32768,1024):
                timing.active=(phase,document,start,start+1024)
                assert getattr(layer,phase)(start,flag=document) is result
    timing.active=None;rows=timing.collect()['samples']
    assert len(rows)==384 and all(row['CUDA_stream_span_seconds']==.0025 for row in rows)
    assert calls[1:4]==['event',('forward',(0,),dict(flag=0)),'event']
    timing.restore();assert timing.restored and not timing.restores and not timing.samples
    assert 'forward' not in vars(layer) and 'backward' not in vars(layer)
    assert layer.forward==original


def test_packet_scope_clears_after_original_failure_and_owned_hooks_restore(monkeypatch):
    layer=SimpleNamespace(index=21,forward=lambda *a:None,backward=lambda *a:None)
    old=layer.forward
    timing=profile.Timings(None,[SimpleNamespace(layers=[layer])])
    overlap=object.__new__(profile.Overlap);overlap.layer_timings=timing;overlap.repetition=1
    def timed(self,phase,document,start,end,operation,*args):
        assert timing.active==(phase,document,start,end)
        return operation(*args)
    monkeypatch.setattr(profile.parent.Overlap,'timed',timed)
    def fail():raise RuntimeError('original operation failure')
    with pytest.raises(RuntimeError,match='original operation failure'):
        overlap.timed('backward',3,1024,2048,fail)
    assert timing.active is None
    timing.restore();assert layer.forward is old
