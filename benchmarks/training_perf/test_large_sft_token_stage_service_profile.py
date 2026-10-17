from types import SimpleNamespace

from benchmarks.training_perf import large_sft_token_stage_service_profile as candidate


def test_actual_observer_source_keeps_original_worker_except_post_sync_collection():
    before,after,count=candidate.SEAM
    assert count==1 and candidate.source().replace(after,before,1)==candidate.parent.parent.source()
    assert candidate.rank_main.__globals__['layers'].Stage is candidate.Stage
    assert candidate.rank_main.__globals__['schedule'] is candidate.parent.rank_main.__globals__['schedule']
    assert candidate.main.__globals__['rank_main'] is candidate.rank_main
    assert candidate.main.__globals__['validate_plan'] is candidate.validate_plan


def test_real_forward_and_backward_return_original_objects_without_extra_sync(monkeypatch):
    events=[];calls=[]
    class Event:
        def __init__(self,**kwargs):assert kwargs==dict(enable_timing=True)
        def record(self):events.append('record')
        def query(self):return True
        def elapsed_time(self,other):return 2.
    execution=object.__new__(candidate.Stage)
    execution.torch=SimpleNamespace(cuda=SimpleNamespace(Event=Event))
    execution.profile_visit=7;execution.profile_events=[]
    hidden=SimpleNamespace(shape=(1,1024,5376));incoming=SimpleNamespace(shape=(1,468,5376))
    output=object();gradients=object()
    monkeypatch.setattr(candidate.parent.packed._layers.Stage,'forward',lambda self,*args:(calls.append(args),output)[1])
    monkeypatch.setattr(candidate.parent.packed._layers.Stage,'backward',lambda self,*args:(calls.append(args),gradients)[1])
    assert execution.forward(hidden,0) is output
    assert execution.backward(31744,incoming,'parameters') is gradients
    assert calls==[(hidden,0),(31744,incoming,'parameters')] and len(events)==4
    samples=execution.collect(1)
    assert [(row['document'],row['start'],row['end']) for row in samples]==[(1,0,1024),(1,31744,32212)]
    assert all(row['CUDA_stream_span_seconds']==.002 for row in samples) and execution.profile_events==[]
