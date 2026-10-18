from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_resident_completion_pipeline as worker


class Observer:
    def __init__(self,torch,rank):self.rows=[];self.closed=False
    def submit(self,row,before):self.rows.append((row,before))
    def finish(self):self.closed=True;return {'closed':True,'rows':self.rows}


def overlap(monkeypatch):
    calls=[]
    def layer(index,document):
        def forward(*args):calls.append(('forward',index,args));return args[0]
        def backward(*args):calls.append(('backward',index,args));return ('gradient',args[1])
        return SimpleNamespace(index=index,values=SimpleNamespace(document=document),forward=forward,backward=backward)
    def initialize(self,*args,**kwargs):
        self.torch=SimpleNamespace(cuda=SimpleNamespace(current_device=lambda:3))
        self.repetition=-1
        self.states=[SimpleNamespace(layers=[layer(21,0),layer(23,0)]),SimpleNamespace(layers=[layer(21,1),layer(23,1)])]
    monkeypatch.setattr(worker.parent.parent.training.Overlap,'__init__',initialize)
    monkeypatch.setattr(worker.audit.completion,'Observer',Observer)
    return worker.Overlap(),calls


def test_real_context_document_owner_tail_and_original_results(monkeypatch):
    run,calls=overlap(monkeypatch);value=SimpleNamespace(shape=(1,444,5376));layer=run.states[1].layers[0]
    run.repetition=0
    assert layer.forward(value,31744) is value and run.completion_observer.rows==[]
    run.repetition=1;layer.values.document=5
    assert layer.forward(value,31744) is value
    assert layer.backward(31744,value,['parameter'])==('gradient',value)
    rows=[r for r,_ in run.completion_observer.rows]
    assert rows==[dict(rank=3,repetition=1,layer=21,document=5,phase=p,start=31744,end=32188) for p in ('forward','backward')]
    assert [x[0] for x in calls]==['forward','forward','backward']
    assert calls[-1][-1][-1]==['parameter']
    assert all(before>0 for _,before in run.completion_observer.rows)


def test_head_observation_excludes_warmup_and_does_not_count_outer_packets(monkeypatch):
    run,_=overlap(monkeypatch)
    def timed(self,phase,document,start,end,operation,*args):return operation(*args)
    monkeypatch.setattr(worker.parent.parent.training.Overlap,'timed',timed)
    run.repetition=0
    assert run.timed('head',5,0,32157,lambda x:x,7)==7
    run.repetition=1
    assert run.timed('forward',5,0,1024,lambda:11)==11
    assert run.timed('head',5,0,32157,lambda x:x,13)==13
    assert len(run.completion_observer.rows)==1
    assert run.completion_observer.rows[0][0]==dict(rank=3,repetition=1,layer=60,document=5,phase='head',start=0,end=32157)


def test_final_existing_sync_callback_retires_observer_before_close(monkeypatch):
    run,_=overlap(monkeypatch);calls=[]
    monkeypatch.setattr(worker.parent,'record_profile',lambda scope:calls.append(scope['repetition']))
    scope=dict(repetition=1,report={},execution=run)
    worker.record_profile(scope);assert not run.completion_observer.closed
    with pytest.raises(AssertionError,match='retire'):run.close()
    scope['repetition']=2;worker.record_profile(scope)
    monkeypatch.setattr(worker.parent.parent.training.Overlap,'close',lambda self:{'original_closed':True})
    assert run.close()=={'original_closed':True} and calls==[1,2]
    assert scope['report']['native_operation_completion']['closed']


def test_actual_worker_uses_observed_overlap_and_same_root_owner_bindings():
    assert worker._worker.__code__ is worker.parent._worker.__code__
    assert worker._worker.__globals__['_make_execution'] is worker.make_execution
    assert worker.make_execution.__globals__['training'].Overlap is worker.Overlap
    assert worker._worker.__globals__['_resident'] is worker.parent.resident
    assert worker.rank_main.__code__ is worker.parent.rank_main.__code__
    assert worker.rank_main.__globals__['_worker'] is worker._worker


def test_unpromising_model_cannot_admit_GPU_observation(monkeypatch):
    previous={};proof=dict(passed=True,full_model_memory_admitted_for_this_short_run=True,measured_loop_MFU_percent=49.99)
    monkeypatch.setattr(worker.parent,'reference',lambda record:proof if record=='readout' else previous)
    monkeypatch.setattr(worker.parent,'validate_plan',lambda plan:plan)
    with pytest.raises(AssertionError,match='unpromising'):
        worker.validate_plan(dict(completion_control_plan='plan',completion_control_readout='readout'))
