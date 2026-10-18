import inspect

import pytest

from benchmarks.training_perf import large_sft_connections32_pipeline as worker


def test_only_connection_environment_and_reporting_change_before_cuda_import():
    source=worker.source();inverse=source
    for before,after in reversed(worker.SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==worker.parent.source()
    for name in ('CUDA_DEVICE_MAX_CONNECTIONS','CUDA_DEVICE_MAX_COPY_CONNECTIONS'):
        assert source.index(f"os.environ['{name}']='32'")<source.index('    import torch\n')
    assert worker._worker.__globals__['_resident'] is worker.parent.resident
    assert worker._worker.__globals__['_make_execution'] is worker.parent.make_execution
    assert worker._worker.__globals__['_record_stage_profile'] is worker.parent.record_profile
    assert worker.rank_main.__code__ is worker.parent.rank_main.__code__


def test_all_original_result_guards_retained_except_two_effective_connection_values():
    before="        assert result['CUDA_DEVICE_MAX_CONNECTIONS']=='8'"
    after="        assert result['CUDA_DEVICE_MAX_CONNECTIONS']==result['CUDA_DEVICE_MAX_COPY_CONNECTIONS']=='32'"
    assert worker.result_source().replace(after,before,1)==inspect.getsource(worker.parent.validate_results)
    assert worker.validate_results.__globals__['validate_plan'] is worker.validate_plan
    assert worker._readout.__globals__['validate_results'] is worker.validate_results


def test_changed_objective_cannot_hide_behind_connection_trial_metadata(monkeypatch):
    previous=dict(operation={'global_target_tokens':2027})
    monkeypatch.setattr(worker.parent,'reference',lambda record:previous)
    monkeypatch.setattr(worker.parent,'validate_plan',lambda plan:plan)
    with pytest.raises(AssertionError,match='preserve recipe'):
        worker.validate_plan(dict(artifact_directory='/tmp/trial',job_label='trial',
            connections_control_plan={},operation={'global_target_tokens':2028}))


def test_wrong_connection_count_fails_before_any_trace_review(monkeypatch):
    previous=dict(operation={'global_target_tokens':2027})
    monkeypatch.setattr(worker.parent,'reference',lambda record:previous)
    monkeypatch.setattr(worker.parent,'validate_plan',lambda plan:plan)
    plan=dict(previous,artifact_directory='/tmp/trial',job_label='trial',
        connections_control_plan={},CUDA_DEVICE_MAX_CONNECTIONS=32,CUDA_DEVICE_MAX_COPY_CONNECTIONS=8)
    with pytest.raises(AssertionError):worker.validate_plan(plan)


def test_artifact_root_is_rejected_before_control_validation(tmp_path):
    with pytest.raises(AssertionError,match='Per-run artifact'):
        worker.validate_plan(dict(artifact_directory=str(tmp_path),job_label='trial'))


@pytest.mark.parametrize('mutation',(None,'other_control','unqualified_trace'))
def test_trace_review_joins_actual_command_plan_format_and_exact_control(tmp_path,mutation):
    def record(name,value):
        path=tmp_path/name;worker.base.write(path,value)
        return dict(path=str(path),sha256=worker.base.sha(path))
    control=record('control.json',{'model':'same'})
    traced_control=control if mutation!='other_control' else record('other.json',{'model':'different'})
    traced_plan=record('traced_plan.json',dict(transport_trace_control_plan=traced_control))
    traced_job=record('traced_job.json',dict(command=['python','entry.py','--plan',traced_plan['path'],'--output','worker'],
        source_sha256={traced_plan['path']:traced_plan['sha256']}))
    raw=record('raw_trace.json',{'CPU_test_fixture':True});raw.update(rank=3,bytes=(tmp_path/'raw_trace.json').stat().st_size)
    observed=record('observed.json',dict(passed=True,timing_excluded_from_speed_promotion=True,records={'job':traced_job},transport_kernel_traces=[raw]))
    trace=record('trace.json',dict(all_sampled_native_CPU_dispatches_and_annotations_correlated=mutation!='unqualified_trace',model_readout=observed,trace=raw))
    review=record('review.json',dict(admit_one_connections32_model_pilot=True,causal_slowdown_proven=False,
        unobserved_model_control_plan=control,qualified_windowed_model_trace_analysis=trace))
    plan=dict(connections_control_plan=control,connections_model_trace_review=review)
    if mutation is None:worker.check_trace_review(plan)
    else:
        with pytest.raises(AssertionError):worker.check_trace_review(plan)
