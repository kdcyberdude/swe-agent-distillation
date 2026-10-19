from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_completion_bounds_probe as m


def test_witness_reads_host_only_after_real_event_reports_completion(monkeypatch):
    ready=[False];seen=[];stream=object()
    event=SimpleNamespace(query=lambda:ready[0],record=lambda actual:seen.append(actual))
    cuda=SimpleNamespace(Event=lambda:event,current_device=lambda:5)
    host=[SimpleNamespace(item=lambda:seen.append('host') or 1)]
    witness=m.WitnessCUDA(cuda,host,5);wrapped=witness.Event();wrapped.record(stream)
    monkeypatch.setattr(m,'get_ident',lambda:witness.owner+1)
    assert not wrapped.query() and seen==[stream] and not witness.witnesses
    ready[0]=True;assert wrapped.query() and seen==[stream,'host'] and witness.witnesses[0]['index']==0


def test_witness_rejects_wrong_thread_device_or_stale_pinned_value(monkeypatch):
    cuda=SimpleNamespace(Event=lambda:SimpleNamespace(query=lambda:True,record=lambda _:None),current_device=lambda:5)
    witness=m.WitnessCUDA(cuda,[SimpleNamespace(item=lambda:0)],5);wrapped=witness.Event()
    with pytest.raises(AssertionError):wrapped.query()
    monkeypatch.setattr(m,'get_ident',lambda:witness.owner+1)
    with pytest.raises(AssertionError,match='DtoH witness'):wrapped.query()
    cuda.current_device=lambda:0
    with pytest.raises(AssertionError):wrapped.query()
    assert not witness.witnesses
