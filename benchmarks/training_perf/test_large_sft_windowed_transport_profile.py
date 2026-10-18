from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_windowed_transport_profile as worker


def test_exact_eight_backward_packets_and_unchanged_operation_returns(monkeypatch):
    windows=[];calls=[];result=object()
    @contextmanager
    def window():windows.append(True);yield
    def timed(self,phase,document,start,end,operation,*args):
        calls.append((phase,document,start,end,args));return operation(*args)
    monkeypatch.setattr(worker.training.Overlap,'timed',timed)
    run=worker.Overlap.__new__(worker.Overlap);run.repetition=1;run.bounded_capture=SimpleNamespace(CPU_window=window)
    for doc in range(6):
        for phase in ('forward','backward'):
            for start in range(0,32768,1024):
                assert run.timed(phase,doc,start,start+1024,lambda x:x,result) is result
    assert len(windows)==8 and len(calls)==384
    run.repetition=2;run.timed('backward',2,31744,32212,lambda:result)
    assert len(windows)==8


def test_capture_only_attaches_to_actual_GPU3_measured_execution(monkeypatch):
    import sys
    capture=object();monkeypatch.setattr(worker.bounded,'Capture',lambda scope:capture)
    module='vllm.model_executor.layers.quantization.utils'
    monkeypatch.setitem(sys.modules,module,SimpleNamespace(marlin_utils=object()))
    monkeypatch.setattr(worker.bounded,'prepared_groups',lambda policy,cache:{})
    execution=SimpleNamespace();scope=dict(rank=3,repetition=1,execution=execution,policy=object(),weight_cache=object())
    assert worker.begin(scope) is capture and execution.bounded_capture is capture
    for rank,repetition in ((1,1),(0,1),(3,0),(3,2)):
        assert worker.begin(dict(rank=rank,repetition=repetition)) is None


def test_non_profiled_ranks_execute_same_packet_without_a_capture(monkeypatch):
    value=object()
    monkeypatch.setattr(worker.training.Overlap,'timed',lambda self,p,d,s,e,operation,*args:operation(*args))
    run=worker.Overlap.__new__(worker.Overlap);run.repetition=1
    assert run.timed('backward',2,31744,32212,lambda:value) is value


def test_actual_rank_keeps_native_update_source_and_root_owner_bindings():
    assert worker._worker.__code__ is worker.parent._worker.__code__
    assert worker._worker.__globals__['_trace_begin'] is worker.begin
    assert worker._worker.__globals__['_make_execution'] is worker.make_execution
    assert worker._worker.__globals__['_retain_failure_snapshot'] is worker.retain_failure
    assert worker.make_execution.__globals__['training'].Overlap is worker.Overlap
    assert worker._worker.__globals__['_resident'] is worker.parent.parent.resident
    assert worker.rank_main.__code__ is worker.parent.rank_main.__code__


def test_ancestor_capture_pin_cannot_admit_unproven_collector(monkeypatch):
    monkeypatch.setattr(worker.parent.parent,'reference',lambda record:dict(tested_capture_source=dict(path='/tmp/another_capture.py',sha256='other')))
    with pytest.raises(AssertionError,match='another implementation'):worker.validate_capture_proof({})


def test_failed_model_restores_only_owned_shared_apply_hook(monkeypatch):
    calls=[];hook=object();original=object()
    capture=SimpleNamespace(restored=False,marlin=SimpleNamespace(apply_gptq_marlin_linear=hook),
        observed_apply=hook,native=SimpleNamespace(_native_forward=original),original=original,restore=lambda:calls.append('restore'))
    monkeypatch.setattr(worker.parent,'retain_failure',lambda scope:calls.append('retain'))
    worker.retain_failure(dict(_transport_profile=capture))
    assert calls==['restore','retain']
    calls.clear();capture.marlin.apply_gptq_marlin_linear=object()
    worker.retain_failure(dict(_transport_profile=capture));assert calls==['retain']
