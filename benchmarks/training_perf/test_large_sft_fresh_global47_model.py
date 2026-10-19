from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_fresh_global47_model as m


def test_cache_selection_and_bindings_preserve_actual_worker_math():
    assert len(m.GPU_MLP)==31 and set(m.GPU_MLP)^set(m.parent.parent.parent.GPU_MLP)=={46,47}
    assert m.worker.__code__ is m.parent.worker.__code__
    assert m.worker.__globals__['_record_optimizer'] is m.parent.worker.__globals__['_record_optimizer']
    assert m.execute.__code__ is m.native_execution.__code__
    assert m.execute.__globals__['training'] is m.native_execution.__globals__['training']
    assert m.owned_rank.__globals__['anchors'] is m.placement
    assert m.native_binding.__wrapped__.__globals__['Cache'] is m.Cache
    assert len(m.expected_cases())==16


def test_capture_follows_original_matmul_without_changing_its_return(monkeypatch):
    calls=[];value=object()
    class Incoming:
        shape=(1024,21504)
        def matmul(self,weight):calls.append('native');return value
    monkeypatch.setattr(m.parent.resident.parent.vjp,'selected',lambda spec,rows:True)
    cache=object.__new__(m.Cache);cache.stats=dict(rank=4,native_calls=0)
    cache.capture_open=True;cache.captured={};cache.capture=lambda *a:calls.append('capture')
    assert m.Cache.matmul(cache,None,Incoming(),None,dict(stem='gate')) is value
    assert calls==['native','capture'] and cache.stats['native_calls']==1
    cache.capture_open=False
    assert m.Cache.matmul(cache,None,Incoming(),None,dict(stem='gate')) is value
    assert calls==['native','capture','native']


def test_capture_closes_before_measured_updates(monkeypatch):
    monkeypatch.setitem(m.parent.worker.__globals__,'_record_stage_profile',lambda scope:None)
    cache=SimpleNamespace(captured=dict.fromkeys(m.expected_cases(),{}),capture_open=True)
    scope=dict(rank=4,repetition=0,weight_cache=cache,report={});m.record_profile(scope)
    assert not cache.capture_open and scope['report']['actual_GPU4_VJP_inputs']['reset_warmup_only']
    scope['repetition']=1;m.record_profile(scope)
    cache.capture_open=True
    with pytest.raises(AssertionError):m.record_profile(scope)


def test_recipe_changes_cannot_hide_behind_cache_placement():
    previous=dict(token_GPU_MLP=list(m.parent.parent.parent.GPU_MLP),cost=dict(host_max_ram_gib=164),updates=2)
    plan={**previous,'token_GPU_MLP':list(m.GPU_MLP),'capture_actual_GPU4_VJP_incomings':True}
    m.unchanged_recipe(plan,previous)
    for changes in (dict(updates=3),dict(cost=dict(host_max_ram_gib=208)),dict(unapproved=True)):
        with pytest.raises(AssertionError):m.unchanged_recipe({**plan,**changes},previous)
