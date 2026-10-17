from types import SimpleNamespace

from benchmarks.training_perf import large_sft_cached31_service_profile as candidate


def test_actual_worker_and_auditors_keep31_geometry_and_only_add_post_sync_collection():
    before,after,_=candidate.observer.SEAM
    assert candidate.source().replace(after,before,1)==candidate.parent.source()
    assert candidate._worker.__globals__['layers'].Stage is candidate.Stage
    assert candidate._worker.__globals__['schedule'].GPU_MLP==candidate.parent.parent.GPU_MLP
    assert candidate._validate_cache.__globals__['parent'] is candidate.parent
    assert candidate._profile_readout.__globals__['parent'] is candidate.parent
    assert candidate._cache_readout.__globals__['parent'].readout is candidate._profile_readout
    assert candidate.main.__globals__['rank_main'] is candidate.rank_main
    assert candidate.main.__globals__['validate_plan'] is candidate.validate_plan


def test_wrappers_preserve_real_parent_results_and_add_no_synchronization(monkeypatch):
    events=[];calls=[]
    class Event:
        def __init__(self,**kwargs):assert kwargs==dict(enable_timing=True)
        def record(self):events.append('record')
        def query(self):return True
        def elapsed_time(self,other):return 1.
    execution=object.__new__(candidate.Stage)
    execution.torch=SimpleNamespace(cuda=SimpleNamespace(Event=Event))
    execution.profile_visit=7;execution.profile_events=[]
    hidden=SimpleNamespace(shape=(1,1024,5376));incoming=SimpleNamespace(shape=(1,468,5376))
    forward=object();backward=object()
    monkeypatch.setattr(candidate.parent.parent.Stage,'forward',lambda self,*args:(calls.append(args),forward)[1])
    monkeypatch.setattr(candidate.parent.parent.Stage,'backward',lambda self,*args:(calls.append(args),backward)[1])
    assert execution.forward(hidden,0) is forward
    assert execution.backward(31744,incoming,'parameters') is backward
    assert calls==[(hidden,0),(31744,incoming,'parameters')] and len(events)==4
    assert len(execution.collect(1))==2
