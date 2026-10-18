import gc
import json
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_ans_allocation_trace as trace


def test_trace_preserves_pointer_accounting_and_value_before_stream_release():
    released=[]
    class Value:
        def data_ptr(self):return 256
        def numel(self):return 17
        def __del__(self):released.append('value')
    class Stream:
        device=3;ptr=0
        def __del__(self):released.append('stream')
    ledger=trace.allocation.Ledger()
    with trace.binding() as (log,proof):
        buffer=trace.allocation.Buffer(Value(),Stream(),ledger)
        assert buffer.ptr==256 and ledger.live==17
        assert not log.report()['all_callback_owners_closed']
        del buffer;gc.collect()
    assert proof['source_restored'] and trace.allocation.Buffer is trace.Original
    assert ledger.live==0 and released==['value','stream']
    assert [r['event'] for r in log.events]==['allocate','release']
    assert log.events[0]['ticket']==log.events[1]['ticket']==0
    assert log.report()['peak_live_requested_bytes']==17 and log.report()['all_callback_owners_closed']


def test_failure_restores_original_source_and_nested_binding_is_rejected():
    with pytest.raises(RuntimeError,match='probe failure'):
        with trace.binding() as (_,proof):
            with pytest.raises(AssertionError,match='Another callback'):
                with trace.binding():pass
            raise RuntimeError('probe failure')
    assert proof['source_restored'] and trace.allocation.Buffer is trace.Original


def test_budget_reserves_release_events_and_never_acquires_rejected_buffer(monkeypatch):
    monkeypatch.setattr(trace,'MAX_EVENTS',4)
    ledger=trace.allocation.Ledger()
    value=SimpleNamespace(data_ptr=lambda:256,numel=lambda:17)
    stream=SimpleNamespace(device=0,ptr=0)
    with trace.binding() as (log,_):
        first=trace.allocation.Buffer(value,stream,ledger)
        second=trace.allocation.Buffer(value,stream,ledger)
        with pytest.raises(AssertionError,match='event budget'):
            trace.allocation.Buffer(value,stream,ledger)
        assert ledger.live==34 and ledger.calls==2
        del first,second;gc.collect()
    assert len(log.events)==4 and log.report()['all_callback_owners_closed'] and ledger.live==0


def test_probe_joins_callback_trace_to_the_existing_record_report(tmp_path,monkeypatch):
    from benchmarks.training_perf import large_sft_ans_allocation_trace_probe as probe
    def records(plan,output):
        backends=[]
        for card in (3,0):
            ledger=trace.allocation.Ledger()
            value=SimpleNamespace(data_ptr=lambda:256,numel=lambda:17)
            buffer=trace.allocation.Buffer(value,SimpleNamespace(device=card,ptr=0),ledger)
            del buffer
            backends.append(dict(proof=dict(native_device_allocator=ledger.report())))
        (output/'result.json').write_text(json.dumps(dict(complete=True,passed=True,backends=backends)))
    monkeypatch.setattr(probe.parent,'run',records)
    probe.run({},tmp_path)
    result=json.loads((tmp_path/'result.json').read_text())
    report=json.loads((tmp_path/'allocator_lifetime_trace.json').read_text())
    assert result['callback_lifetime_trace']['sha256']==probe.base.sha(tmp_path/'allocator_lifetime_trace.json')
    assert report['all_callback_owners_closed'] and report['allocation_calls']==2 and report['source_restored']
