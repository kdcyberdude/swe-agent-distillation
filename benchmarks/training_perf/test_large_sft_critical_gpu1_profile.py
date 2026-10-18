import inspect

import pytest

from benchmarks.training_perf import large_sft_critical_gpu1_profile as worker


def test_only_trace_target_changes_and_original_windowed_compute_stays_active():
    assert worker.begin_source().replace("scope['rank']==1","scope['rank']==3")==inspect.getsource(worker.window.begin)
    assert worker.plan_source().replace("plan['transport_trace_physical_GPUs']==[1]","plan['transport_trace_physical_GPUs']==[3]")==inspect.getsource(worker.window.validate_plan)
    assert worker._worker.__code__ is worker.window._worker.__code__
    assert worker._worker.__globals__['_trace_begin'] is worker.begin
    for name in ('_make_execution','_record_stage_profile','_retain_failure_snapshot'):
        assert worker._worker.__globals__[name] is worker.window._worker.__globals__[name]


def test_artifact_budget_always_restores_after_failure():
    original=worker.resident.TRACE_LIMIT
    with pytest.raises(RuntimeError):
        with worker.artifact_budget():
            assert worker.resident.TRACE_LIMIT==3*2**30
            raise RuntimeError('Retain first failure')
    assert worker.resident.TRACE_LIMIT==original


def test_validator_and_readout_use_same_bounded_export_guard(monkeypatch):
    original=worker.resident.TRACE_LIMIT
    def validate(plan):assert worker.resident.TRACE_LIMIT==3*2**30;return plan
    def readout(directory):assert worker.resident.TRACE_LIMIT==3*2**30;return dict(passed=True)
    monkeypatch.setattr(worker,'_validate',validate);monkeypatch.setattr(worker,'_readout',readout)
    value=dict(artifact_directory='/tmp/trace-job',job_label='trace-job')
    assert worker.validate_plan(value) is value
    assert worker.readout('/tmp/closed')['transport_trace_artifact_budget_bytes']==3*2**30
    assert worker.resident.TRACE_LIMIT==original


def test_cpu3_collector_proof_cannot_admit_gpu1(monkeypatch):
    monkeypatch.setattr(worker.window.parent.parent,'reference',lambda record:dict(physical_gpu=3))
    with pytest.raises(AssertionError,match='actualGPU1'):worker.validate_capture_proof({})


def test_artifact_root_rejects_before_expensive_plan_checks(monkeypatch):
    monkeypatch.setattr(worker,'_validate',lambda plan:pytest.fail('Bad output path delegated'))
    with pytest.raises(AssertionError,match='Per-run trace directory'):worker.validate_plan(dict(artifact_directory='/tmp/artifacts',job_label='trace-job'))


def test_new_entry_cleanup_and_original_model_readout_are_wired_to_gpu1():
    assert worker._main.__globals__['rank_main'] is worker.rank_main
    assert worker._main.__globals__['validate_plan'] is worker.validate_plan
    assert worker._main.__globals__['__file__']==worker.cleanup_ranks.__globals__['__file__']==worker.__file__
    assert worker.rank_main.__globals__['_worker'] is worker._worker
    assert worker._readout.__globals__['validate_results'] is worker.validate_results
    assert worker._validate_results.__globals__['CARDS']==(1,)
    assert worker._validate_results.__globals__['TRACE_LIMIT']==worker.TRACE_LIMIT==3*2**30
