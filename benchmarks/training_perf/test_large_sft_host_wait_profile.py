from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_host_wait_profile as module


def test_real_take_called_once_original_result_preserved_and_events_are_collected_after_sync():
    calls=[];events=[]
    class Event:
        def __init__(self,**kwargs):assert kwargs==dict(enable_timing=True)
        def record(self):events.append('record')
        def query(self):return True
        def elapsed_time(self,other):return 5.
    owner=SimpleNamespace(profile_visit=8,host_wait_events=[])
    cache=SimpleNamespace(device=SimpleNamespace(index=3),host_width=59136,total=32212,
        host_wait_owner=lambda:owner,host_wait_layer=23,torch=SimpleNamespace(cuda=SimpleNamespace(Event=Event)))
    result=object()
    assert module.profiled_take(lambda cache,start:(calls.append(start),result)[1],cache,31744) is result
    assert calls==[31744] and events==['record','record']
    rows=module.Stage.collect_host_waits(owner,1)
    assert len(rows)==1 and rows[0]['document']==2 and rows[0]['end']==32212
    assert rows[0]['CUDA_wait_scope_seconds']==.005 and not owner.host_wait_events


def test_profile_scope_restores_imported_take_after_failure_and_skips_other_cards(monkeypatch):
    calls=[]
    original=lambda cache,start:calls.append(start) or 'original-result'
    monkeypatch.setattr(module.values.Cache,'take',original)
    cache=SimpleNamespace(device=SimpleNamespace(index=2),host_width=59136)
    with pytest.raises(RuntimeError,match='owned-failure'):
        with module.take_events():
            assert module.values.Cache.take(cache,0)=='original-result'
            raise RuntimeError('owned-failure')
    assert module.values.Cache.take is original and calls==[0]


def test_actual_worker_preserves_updates_and_only_replaces_stage_and_post_sync_collector():
    assert module._worker.__code__ is module.parent._worker.__code__
    assert module._worker.__globals__['layers'].Stage is module.Stage
    assert module._worker.__globals__['_record_stage_profile'] is module.record
    for name in ('schedule','_record_optimizer','_record_trajectory','_record_allocator'):
        assert module._worker.__globals__[name] is module.parent._worker.__globals__[name]
    assert module.main.__globals__['rank_main'] is module.rank_main


def test_root_profile_preserves_root_and_restores_actual_lookahead_method(monkeypatch):
    calls=[];owner=SimpleNamespace(profile_visit=0,host_wait_events=[])
    class Event:
        def __init__(self,**kwargs):pass
        def record(self):calls.append('event')
    cache=SimpleNamespace(device=SimpleNamespace(index=4),host_width=10752,total=32101,
        host_wait_owner=lambda:owner,host_wait_layer=46,torch=SimpleNamespace(cuda=SimpleNamespace(Event=Event)))
    layer=SimpleNamespace(values=cache);root=object()
    original=lambda self,start:(calls.append(('original',start)),root)[1]
    monkeypatch.setattr(module.lookahead.Layer,'previous_root',original)
    with module.take_events():assert module.lookahead.Layer.previous_root(layer,30720) is root
    assert module.lookahead.Layer.previous_root is original
    assert calls==['event',('original',30720),'event'] and owner.host_wait_events[0]['kind']=='lookahead_root'
