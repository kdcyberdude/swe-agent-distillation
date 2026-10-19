from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_fresh_global41_model as model
from benchmarks.training_perf import large_sft_fresh_global41_readout as reader


def test_only_fixed_cache_geometry_changes_in_original_update_and_executor():
    assert model.worker.__code__ is model.parent.worker.__code__
    assert model.execute.__code__ is model.parent.native_execution.__code__
    assert model.execute.__globals__['GPU_MLP']==model.GPU_MLP
    assert model.worker.__globals__['schedule'].GPU_MLP==model.GPU_MLP
    assert model.owned_rank.__globals__['anchors'] is model.placement
    assert set(model.GPU_MLP)^set(model.parent.GPU_MLP)=={41,42} and len(model.GPU_MLP)==31


def test_capture_only_binds_rank4_and_keeps_original_weight_binding(monkeypatch):
    events=[];cache=SimpleNamespace(owner=SimpleNamespace(torch=object()))
    @contextmanager
    def weights(*args,**kwargs):
        events.append(('native_enter',kwargs));yield cache;events.append(('native_exit',kwargs))
    class Capture:
        def __init__(self,torch,total):assert torch is cache.owner.torch and total==32212
        @contextmanager
        def binding(self,frame,active):
            assert frame is model.FRAME;events.append('capture_enter');yield self;events.append('capture_exit')
    monkeypatch.setattr(model.parent,'weights',weights);monkeypatch.setattr(model.attention_capture,'Capture',Capture)
    for rank in (0,4):
        with model.weights(object(),rank=rank,operation={'proof':True}) as actual:assert actual is cache
        assert not model.CAPTURE
    assert events[2][0]=='native_enter' and events[3:5]==['capture_enter','capture_exit']


def test_warm_capture_export_precedes_native_measurement_readiness(monkeypatch,tmp_path):
    events=[]
    monkeypatch.setattr(model.parent,'record_profile',lambda scope:events.append(('native_profile',scope['repetition'])))
    class Capture:
        def export(self,path,lineage):
            events.append(('export',lineage));return dict(path=str(path/'manifest.json'),sha256='capture')
    monkeypatch.setitem(model.CAPTURE,'case',Capture());monkeypatch.setitem(model.parent.ACTIVE,'output',tmp_path)
    plan_path=tmp_path/'plan.json';plan_path.write_text('{}')
    scope=dict(rank=4,repetition=0,plan=dict(plan_path=str(plan_path),fresh_fixture={'fixture':True},checkpoint_identity={'weights':True}),report=dict(initial_adapter_sha256='initial'))
    model.record_profile(scope)
    for repetition in (1,2):scope['repetition']=repetition;model.record_profile(scope)
    assert [event[0] for event in events]==['native_profile','export','native_profile','native_profile']
    assert events[1][1]['initial_adapter_sha256']=='initial' and events[1][1]['repetition']==0
    assert scope['report']['fresh_attention_original_frame_methods_restored_updates']==[0,1,2]
    # The source-identical worker resets Adam, releases the collector and starts
    # the original barrier/timestamp only on the following repetition.
    source=model.parent.parent.source()
    assert "if repetition==1:" in source and "_record_stage_profile(locals())" in source


def test_recipe_guard_rejects_objective_precision_and_cost_changes():
    previous=dict(token_GPU_MLP=list(model.parent.GPU_MLP),operation={'loss':'original'},selective_fast_VJP=False,cost={'bound':720})
    plan={**previous,'token_GPU_MLP':list(model.GPU_MLP)};model.unchanged_recipe(plan,previous)
    for key,value in (('operation',{}),('selective_fast_VJP',True),('cost',{'bound':721})):
        with pytest.raises(AssertionError):model.unchanged_recipe({**plan,key:value},previous)


def test_deep_reader_receives_actual_geometry_and_original_archived_sources():
    assert reader.validate_results.__code__ is reader.parent.validate_results.__code__
    scope=reader.validate_results.__globals__
    assert scope['legacy'].GPU_MLP==model.GPU_MLP and scope['legacy'].schedule.GPU_MLP==model.GPU_MLP
    actual=scope['model'].validate_plan.__globals__['_current_validate']
    assert actual.__globals__['_GPU_MLP']==model.GPU_MLP
    assert actual.__globals__['_archived_sources'] is reader.parent.archived_sources
    assert scope['model'].parent.wire.POLICY==reader.parent.reader_model.parent.wire.POLICY
