"""Retain every witness while avoiding history-sized work at each native fence."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import threading
import time
import pytest

HERE=Path(__file__).with_name('research')
def load(filename,name):
    spec=importlib.util.spec_from_file_location(name,HERE/filename);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
candidate=load('small_sft50_fine_observer.py','observer_candidate')
control=load('small_sft40_fine_observer_v2.py','observer_control')

class Event:
    reads=0
    def __init__(self,handle):self.handle=handle
    @property
    def cuda_event(self):Event.reads+=1;return self.handle
    def receipt(self):return dict(query_count=1)


def observer(module,history):
    obj=object.__new__(module.query.Observer)
    events=[Event(i+1) for i in range(history)]
    rows=[dict(completion_lower_ns=10+i*2,completion_upper_ns=11+i*2,error=None,
               before_record_ns=1,after_record_ns=2,metadata=dict(stream=0,handle=i+1)) for i in range(history)]
    obj.poller=SimpleNamespace(lock=threading.Lock(),events=events,rows=rows,_submitted_rows={id(e):r for e,r in zip(events,rows)})
    obj.event_refs=events;obj.rows=[];obj.pending=[dict(first_proxy=events[-2],last_proxy=events[-1],row={},stream=0)]
    obj.disable_capture=lambda *a,**k:pytest.fail('Unexpected capture failure: '+str(a))
    return obj


@pytest.mark.parametrize('history',[2,128,8000])
def test_pending_collection_matches_original_and_retains_history(history):
    expected=observer(control,history);actual=observer(candidate,history)
    Event.reads=0;expected.collect();old_reads=Event.reads
    Event.reads=0;actual.collect()
    assert actual.rows==expected.rows and actual.pending==expected.pending==[]
    assert len(actual.event_refs)==len(actual.poller.rows)==history
    assert old_reads==2*history and Event.reads==0


def test_indexed_submission_preserves_identity_and_duplicate_rejection():
    obj=object.__new__(candidate.query.core.CompletionObserver)
    obj.lock=threading.Lock();obj.events=[];obj.rows=[];obj.maximum_events=16384;obj.stopped=threading.Event()
    event=Event(123);now=time.monotonic_ns()
    obj.submit(event,before_record_ns=now-10,after_record_ns=now-5,metadata=dict(stream=0))
    assert obj._submitted_rows[id(event)] is obj.rows[0] and obj.events[0] is event
    with pytest.raises(ValueError,match='distinct immutable'):
        obj.submit(event,before_record_ns=now-10,after_record_ns=now-5,metadata=dict(stream=0))
    assert len(obj.rows)==1


def test_incremental_handle_check_and_final_mutation_check(monkeypatch):
    obj=object.__new__(candidate.query.Observer);failures=[]
    obj._published_handles=[31];obj._published_handle_set={31};obj.closed=False
    obj.disable_capture=lambda reason,**kwargs:failures.append(reason)
    obj.publish({},Event(31),'first',1,2)
    assert failures==['event_handle_reuse']
    monkeypatch.setattr(candidate,'original_close',lambda self,**kwargs:None)
    obj.event_refs=[Event(32)];obj.close()
    assert failures[-1]=='event_handle_reuse_or_change'
