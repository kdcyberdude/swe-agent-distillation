from queue import Queue
from types import SimpleNamespace
import pytest
from benchmarks.training_perf import large_sft_completion_poll10 as poll


def test_only_observer_sleep_binding_changes_and_all_GPU_semantics_stay_original():
    native=poll.parent.completion.Observer
    assert poll.Observer.observe.__code__ is native.observe.__code__
    assert poll.Observer.observe.__globals__=={**native.observe.__globals__,'time':poll.clock}
    for name in ('__init__','submit','finish','check_error'):assert getattr(poll.Observer,name) is getattr(native,name)
    assert poll.Binding.__init__.__code__ is poll.parent.Binding.__init__.__code__
    assert poll.Binding.__init__.__globals__=={**poll.parent.Binding.__init__.__globals__,'completion':poll.completion}


def test_every_event_is_queried_until_success_and_only_then_gets_an_upper_timestamp(monkeypatch):
    sleeps=[];devices=[];queries=[]
    monkeypatch.setattr(poll,'time',SimpleNamespace(sleep=sleeps.append))
    def query():
        queries.append(1);return len(queries)==3
    event=SimpleNamespace(query=query);queue=Queue();row=dict(enqueue_before_monotonic_seconds=1.,identity='unchanged')
    queue.put((row,event));queue.put(None)
    observer=SimpleNamespace(torch=SimpleNamespace(cuda=SimpleNamespace(set_device=devices.append)),rank=4,pending=queue,rows=[],error=None)
    poll.Observer.observe(observer)
    assert observer.error is None and devices==[4] and len(queries)==3 and sleeps==[.010,.010]
    assert len(observer.rows)==1 and observer.rows[0]['identity']=='unchanged'
    assert observer.rows[0]['completion_observed_monotonic_seconds']>row['enqueue_before_monotonic_seconds']
    assert queue.empty()


def test_query_failure_is_still_reported_without_a_fabricated_completion():
    def fail():raise RuntimeError('query failed')
    queue=Queue();queue.put((dict(enqueue_before_monotonic_seconds=1.),SimpleNamespace(query=fail)))
    observer=SimpleNamespace(torch=SimpleNamespace(cuda=SimpleNamespace(set_device=lambda rank:None)),rank=0,pending=queue,rows=[],error=None)
    poll.Observer.observe(observer)
    assert isinstance(observer.error,RuntimeError) and not observer.rows
    with pytest.raises(AssertionError):poll.sleep(.005)
