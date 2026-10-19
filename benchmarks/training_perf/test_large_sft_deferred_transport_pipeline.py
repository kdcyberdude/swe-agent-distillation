import pytest

from benchmarks.training_perf import large_sft_deferred_transport_pipeline as worker


def test_only_runtime_construction_changes_model_math_and_original_audit():
    assert worker._worker.__code__ is worker.parent._worker.__code__
    assert worker.rank_main.__code__ is worker.parent.rank_main.__code__
    assert worker._worker.__globals__['_resident'] is worker.parent.resident
    assert worker._worker.__globals__['_record_stage_profile'] is worker.parent.record_profile
    assert worker.Overlap.execute is worker.training.Overlap.execute
    assert worker.Overlap.timed is worker.training.Overlap.timed
    assert worker.Overlap.__init__.__code__ is worker.initialize.__code__
    assert worker.Overlap.__init__.__globals__['wire'].Runtime is worker.wire.Runtime
    assert worker._validate.__code__ is worker.parent.validate_results.__code__
    assert worker._validate.__globals__['validate_plan'] is worker.validate_plan
    assert worker._readout.__globals__['validate_results'] is worker.validate_results


@pytest.mark.parametrize('field,value',[('operation',{'global_target_tokens':2028}),('cost',{'host_max_ram_gib':180})])
def test_changed_objective_or_memory_cap_rejected_before_admission(monkeypatch,tmp_path,field,value):
    previous=dict(operation={'global_target_tokens':2027},cost={'host_max_ram_gib':164})
    monkeypatch.setattr(worker.parent,'reference',lambda record:previous)
    monkeypatch.setattr(worker.parent,'validate_plan',lambda plan:plan)
    plan=dict(previous,artifact_directory=str(tmp_path/'trial'),job_label='trial',deferred_transport_control_plan={})
    plan[field]=value
    with pytest.raises(AssertionError,match='preserve recipe'):worker.validate_plan(plan)


def test_artifact_root_rejected_before_control_loading(tmp_path):
    with pytest.raises(AssertionError,match='Per-run artifact'):
        worker.validate_plan(dict(artifact_directory=str(tmp_path),job_label='trial'))


def test_missing_or_changed_deferral_proof_rejected_in_actual_result_audit(monkeypatch):
    monkeypatch.setattr(worker,'_validate',lambda *args:dict(passed=True))
    monkeypatch.setattr(worker.parent.parent,'programs',lambda plan:({},[]))
    monkeypatch.setattr(worker.wire,'defer',lambda compiled:({},dict(policy=worker.wire.POLICY)))
    with pytest.raises(AssertionError):
        worker.validate_results({},[dict(overlap_lifetimes=[dict(transport={'receive_deferral':{}})])])
