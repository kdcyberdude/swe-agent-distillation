from copy import deepcopy
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_native_completion_pipeline as m


def test_observation_keeps_layer_arguments_results_and_excludes_warmup(monkeypatch):
    events=[]
    class Observer:
        def __init__(self,torch,rank):events.append(('observer',rank))
        def submit(self,sample,before):events.append(('completion',sample,before))
    monkeypatch.setattr(m.completion,'Observer',Observer)
    stage=object.__new__(m.Stage);stage.profile_visit=0;stage.completion_observer=None
    stage.torch=SimpleNamespace(cuda=SimpleNamespace(current_device=lambda:4))
    result=object();value=SimpleNamespace(shape=(1,468,5376));parameters=object()
    def forward(*args):events.append(('forward',args));return result
    def backward(*args):events.append(('backward',args));return result
    layer=SimpleNamespace(index=41,forward=forward,backward=backward)
    stage.observe_layer(layer,'forward');stage.observe_layer(layer,'backward')
    assert layer.forward(value,31744) is result and events==[('forward',(value,31744))]
    stage.profile_visit=8
    assert layer.backward(31744,value,parameters) is result
    assert events[1:3]==[('observer',4),('backward',(31744,value,parameters))]
    assert events[3][1]==dict(rank=4,repetition=1,layer=41,document=2,phase='backward',start=31744,end=32212)
    m.head_end(stage,2,32212,m.head_begin(stage))
    assert events[-1][1]==dict(rank=4,repetition=1,layer=60,document=2,phase='head',start=0,end=32212)


def test_only_head_observation_changes_worker_source_and_finish_follows_existing_sync(monkeypatch):
    restored=m.source()
    for before,after in reversed(m.SEAMS):restored=restored.replace(after,before,1)
    assert restored==m.parent.parent.parent.source()
    assert m.Stage.reset is m.parent.Stage.reset and m.Stage.finish is m.parent.Stage.finish
    assert m._worker.__globals__['layers'].Stage is m.Stage
    assert m.rank_main.__globals__['_worker'] is m._worker
    assert m._main.__globals__['rank_main'] is m.rank_main
    assert m._main.__globals__['validate_plan'] is m.validate_plan
    calls=[]
    monkeypatch.setattr(m.parent.parent.parent.observer,'record_profile',lambda scope:calls.append('original_profile_after_sync'))
    execution=SimpleNamespace(completion_observer=SimpleNamespace(finish=lambda:calls.append('finish') or dict(closed=True)))
    scope=dict(repetition=1,execution=execution,report={});m.record_profile(scope)
    assert calls==['original_profile_after_sync'] and not scope['report']
    scope['repetition']=2;m.record_profile(scope)
    assert calls==['original_profile_after_sync','original_profile_after_sync','finish']
    assert scope['report']['native_operation_completion']==dict(closed=True)


def test_exact_all_six_native_keys_reject_missing_duplicate_padding_warm_and_open_threads():
    stages=[(2,0,9),(0,9,20),(3,20,29),(1,29,41),(4,41,48),(5,48,60)]
    results=[]
    for rank in range(6):
        _,first,last=next(row for row in stages if row[0]==rank)
        samples=[]
        for repetition in (1,2):
            for layer in range(first,last):
                for document,total in enumerate(m.work.TOKENS):
                    for phase in ('forward','backward'):
                        for start in range(0,total,1024):
                            samples.append(dict(rank=rank,repetition=repetition,layer=layer,document=document,phase=phase,
                                start=start,end=min(total,start+1024),enqueue_before_monotonic_seconds=1.,completion_observed_monotonic_seconds=2.))
            if last==60:
                for document,total in enumerate(m.work.TOKENS):
                    samples.append(dict(rank=rank,repetition=repetition,layer=60,document=document,phase='head',start=0,end=total,
                        enqueue_before_monotonic_seconds=1.,completion_observed_monotonic_seconds=2.))
        results.append(dict(native_operation_completion=dict(rank=rank,samples=samples,observed_operations=len(samples),
            all_events_observed_and_observer_thread_closed=True,CPU_lower_before_enqueue_and_upper_after_CUDA_query=True)))
    proof=m.check_coverage(results,stages)
    assert proof['all46092_native_layer_head_operation_identities_and_bounds_checked'] and not proof['sustained_MFU_qualified']
    for key,value in [('end',32768),('repetition',0),('completion_observed_monotonic_seconds',.5)]:
        bad=deepcopy(results);bad[0]['native_operation_completion']['samples'][0][key]=value
        with pytest.raises(AssertionError):m.check_coverage(bad,stages)
    bad=deepcopy(results);bad[1]['native_operation_completion']['samples'][0]=bad[1]['native_operation_completion']['samples'][1]
    with pytest.raises(AssertionError):m.check_coverage(bad,stages)
    bad=deepcopy(results);bad[2]['native_operation_completion']['samples'].pop()
    with pytest.raises(AssertionError):m.check_coverage(bad,stages)
    bad=deepcopy(results);bad[3]['native_operation_completion']['all_events_observed_and_observer_thread_closed']=False
    with pytest.raises(AssertionError):m.check_coverage(bad,stages)
