import pytest

from benchmarks.training_perf import large_sft_windowed_trace_budget as worker


def test_only_export_guard_changes_and_always_restores_after_failure():
    original=worker.parent.parent.TRACE_LIMIT
    begin=worker.parent.begin;finish=worker.parent.bounded.Capture.finish
    with pytest.raises(RuntimeError):
        with worker.artifact_budget():
            assert worker.parent.parent.TRACE_LIMIT==2*2**30
            assert worker.parent.begin is begin and worker.parent.bounded.Capture.finish is finish
            raise RuntimeError('preserve original failure')
    assert worker.parent.parent.TRACE_LIMIT==original


def test_plan_and_readout_use_same_transient_artifact_budget(monkeypatch):
    original=worker.parent.parent.TRACE_LIMIT
    def validate(plan):assert worker.parent.parent.TRACE_LIMIT==2*2**30;return plan
    def readout(directory):assert worker.parent.parent.TRACE_LIMIT==2*2**30;return {'passed':True}
    monkeypatch.setattr(worker.parent,'validate_plan',validate);monkeypatch.setattr(worker.parent,'readout',readout)
    value=dict(artifact_directory='/tmp/trace-job',job_label='trace-job');assert worker.validate_plan(value) is value
    assert worker.readout(value)['transport_trace_artifact_budget_bytes']==2*2**30
    assert worker.parent.parent.TRACE_LIMIT==original


def test_controller_and_owned_cleanup_use_new_entry_but_same_worker():
    assert worker._main.__code__ is worker.parent.main.__code__
    assert worker._main.__globals__['rank_main'] is worker.parent.rank_main
    assert worker._main.__globals__['__file__']==worker.__file__
    assert worker.cleanup_ranks.__globals__['__file__']==worker.__file__


def test_artifact_root_fails_before_source_hashing_or_gpu_admission(monkeypatch):
    monkeypatch.setattr(worker.parent,'validate_plan',lambda plan:pytest.fail('Bad output path must fail first'))
    with pytest.raises(AssertionError,match='per-run directory'):
        worker.validate_plan(dict(artifact_directory='/tmp/artifacts',job_label='trace-job'))
