import pytest

from benchmarks.training_perf import large_sft_peer_receive_pipeline as worker


def test_only_runtime_constructor_changes_winning_host_model_and_audits():
    assert worker._worker.__code__ is worker.parent._worker.__code__
    assert worker.rank_main.__code__ is worker.parent.rank_main.__code__
    for name in ('_resident','_record_stage_profile'):
        assert worker._worker.__globals__[name] is worker.parent._worker.__globals__[name]
    assert worker.Overlap.execute is worker.parent.Overlap.execute
    assert worker.Overlap.timed is worker.parent.Overlap.timed
    assert worker.Overlap.__init__.__code__ is worker.initialize.__code__
    assert worker.Overlap.__init__.__globals__['wire'].Runtime is worker.wire.Runtime
    assert worker._validate.__code__ is worker.parent._validate.__code__
    assert worker._validate.__globals__['validate_plan'] is worker.validate_plan
    assert worker._host.__code__ is worker.parent.validate_results.__code__
    assert worker._host.__globals__['_validate'] is worker._validate
    assert worker._readout.__globals__['validate_results'] is worker.validate_results


@pytest.mark.parametrize('field,value',[('operation',{'global_target_tokens':2028}),('cost',{'host_max_ram_gib':180})])
def test_objective_or_cap_change_cannot_hide_in_queue_metadata(monkeypatch,field,value):
    old=dict(operation={'global_target_tokens':2027},cost={'host_max_ram_gib':164})
    monkeypatch.setattr(worker.parent.parent,'reference',lambda record:old)
    monkeypatch.setattr(worker.parent,'validate_plan',lambda plan:plan)
    plan=dict(old,artifact_directory='/tmp/trial',job_label='trial',peer_receive_control_plan={});plan[field]=value
    with pytest.raises(AssertionError,match='preserve recipe'):worker.validate_plan(plan)


def test_artifact_root_rejected_before_reading_control(tmp_path):
    with pytest.raises(AssertionError,match='Per-run artifact'):
        worker.validate_plan(dict(artifact_directory=str(tmp_path),job_label='trial'))


@pytest.mark.parametrize('field,value',[('peers',[3]),('all_workers_closed',False),('atomic_shared_H2D_enqueue',False)])
def test_wrong_peer_progress_lifecycle_proof_rejected(monkeypatch,field,value):
    monkeypatch.setattr(worker,'_host',lambda *args:dict(passed=True))
    compiled=dict(gpus=list(range(6)),programs=[[dict(kind='recv',peer=1)]]+[[] for _ in range(5)])
    monkeypatch.setattr(worker.parent.parent.parent,'programs',lambda plan:(compiled,[]))
    proof=dict(policy=worker.wire.POLICY,peers=[1],all_workers_closed=True,atomic_shared_H2D_enqueue=True);proof[field]=value
    with pytest.raises(AssertionError):
        worker.validate_results({},[dict(overlap_lifetimes=[dict(transport=dict(peer_receive_progress=proof))])])
