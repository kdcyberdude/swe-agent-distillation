from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_resident_transport_profile as worker


def scope(tmp_path):
    calls=[]
    class Profile:
        def start(self):calls.append('start')
        def stop(self):calls.append('stop')
        def export_chrome_trace(self,path):calls.append('export');worker.Path(path).write_text('{}')
    @contextmanager
    def record(label):
        calls.append(label);yield
    def make(**kwargs):
        assert kwargs==dict(activities=['CPU','CUDA'],record_shapes=False,profile_memory=False,with_stack=False)
        return Profile()
    profiler=SimpleNamespace(profile=make,record_function=record,ProfilerActivity=SimpleNamespace(CPU='CPU',CUDA='CUDA'))
    def forward(inputs,spec):calls.append(('original',inputs,spec));return inputs
    native=SimpleNamespace(_native_forward=forward)
    return dict(torch=SimpleNamespace(profiler=profiler),native=native,rank=1,repetition=1,output=tmp_path,report={}),calls,forward


def test_actual_native_inputs_results_shapes_and_hook_restoration(tmp_path):
    values,calls,original=scope(tmp_path);capture=worker.begin(values)
    inputs=SimpleNamespace(numel=lambda:1024*5376);spec=dict(group_shape=(21504,5376),layer=34,stem='mlp.gate_proj')
    assert values['native']._native_forward(inputs,spec) is inputs
    proof=capture.finish()
    assert values['native']._native_forward is original and proof['native_forward_hook_restored']
    assert proof['native_forward_annotation_calls']==1 and proof['excluded_from_speed_promotion']
    assert 'SFT_Marlin[L=34,M=1024,N=21504,K=5376,stem=mlp.gate_proj]' in calls
    assert calls[0]=='start' and calls[-2:]==['stop','export']


def test_only_selected_first_measured_ranks_are_profiled(tmp_path):
    values,_,_=scope(tmp_path)
    for rank,repetition in ((0,1),(2,1),(4,1),(5,1),(1,0),(3,2)):
        assert worker.begin({**values,'rank':rank,'repetition':repetition}) is None


def test_failure_restores_native_hook_without_waiting_for_failed_peers(tmp_path,monkeypatch):
    values,calls,original=scope(tmp_path);capture=worker.begin(values);values['_transport_profile']=capture
    monkeypatch.setitem(worker.parent._scope,'_retain_failure_snapshot',lambda scope:calls.append('retained'))
    worker.retain_failure(values)
    assert values['native']._native_forward is original
    assert calls==['start','retained'] and values['report']['transport_trace_incomplete']['trace_complete'] is False


def test_trace_closes_before_original_per_document_export(tmp_path,monkeypatch):
    values,_,_=scope(tmp_path)
    class Capture:
        def finish(self):values['closed']=True;return {'trace':True}
    values['_transport_profile']=Capture()
    monkeypatch.setattr(worker.parent,'record_profile',lambda scope:scope['closed'])
    worker.record_profile(values)
    assert values['report']['transport_kernel_trace']=={'trace':True}


def test_failure_retains_foreign_active_hook_and_original_failure_path(tmp_path,monkeypatch):
    values,calls,_=scope(tmp_path);capture=worker.begin(values);values['_transport_profile']=capture
    foreign=lambda *args:None;values['native']._native_forward=foreign
    monkeypatch.setitem(worker.parent._scope,'_retain_failure_snapshot',lambda scope:calls.append('retained'))
    worker.retain_failure(values)
    assert values['native']._native_forward is foreign and calls[-1]=='retained'
    assert not values['report']['transport_trace_incomplete']['native_forward_hook_restored']


def test_rank_source_changes_only_profile_start_and_keeps_exact_update_math():
    source=worker.source()
    assert source.replace(worker.AFTER,worker.BEFORE,1)==worker.parent.source()
    assert worker._worker.__globals__['_trace_begin'] is worker.begin
    assert worker._worker.__globals__['_resident'] is worker.parent.resident
    assert worker.rank_main.__code__ is worker.parent.rank_main.__code__


def test_recipe_change_cannot_hide_behind_trace_metadata(monkeypatch):
    previous={'operation':{'global_target_tokens':2027}}
    monkeypatch.setattr(worker.parent,'reference',lambda record:previous)
    monkeypatch.setattr(worker.parent,'validate_plan',lambda plan:plan)
    with pytest.raises(AssertionError,match='preserve'):
        worker.validate_plan(dict(transport_trace_control_plan={},operation={'global_target_tokens':2028}))
