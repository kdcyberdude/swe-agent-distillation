from types import SimpleNamespace
from pathlib import Path
import pytest
from benchmarks.training_perf import large_sft_fresh_async_completion_model as model
from benchmarks.training_perf import large_sft_fresh_async_completion_readout as reader


def test_observer_binding_preserves_native_execution_and_closes_after_original_join(monkeypatch):
    calls=[];execution=SimpleNamespace(close=lambda:calls.append('native_CUDA_join_and_resource_close') or {'closed':True})
    scope=dict(report={},plan=dict(token_stages=[[0,0,60]]))
    monkeypatch.setattr(model,'native_execution',lambda actual:calls.append(('native_execution',actual)) or execution)
    def bind(actual,stages):
        assert actual is execution and stages is scope['plan']['token_stages']
        calls.append('bind_before_warmup')
        return SimpleNamespace(finish=lambda:calls.append('finish_all_events') or {'observed':True})
    monkeypatch.setattr(model.completion,'Binding',bind)
    assert model.make_execution(scope) is execution
    assert execution.close()=={'closed':True} and scope['report']['packet_completion']=={'observed':True}
    assert calls==[('native_execution',scope),'bind_before_warmup','native_CUDA_join_and_resource_close','finish_all_events']


def test_all_worker_math_and_async_diagnostics_and_deep_reader_are_preserved():
    assert model.worker.__code__ is model.parent.worker.__code__
    for key,value in model.parent.worker.__globals__.items():
        if key!='_make_execution':assert model.worker.__globals__[key] is value
    assert model.owned_rank.__globals__['_worker'] is model.worker
    assert model.bound_rank.__globals__['owned_rank'] is model.owned_rank
    assert model.bound_outer.__globals__['bound_rank'] is model.bound_rank
    assert model.rank_main.__globals__['bound_outer'] is model.bound_outer
    assert reader.closed_validate.__globals__['parent'].validate_plan is reader.parent.closed_validate
    assert reader.validate_results.__code__ is reader.parent.validate_results.__code__
    assert reader.validate_results.__globals__['model'].validate_plan is reader.closed_validate
    assert reader.read_async.__code__ is reader.parent.closed.__code__


def test_admission_requires_above50_control_and_rejects_changes_to_bounds_or_diagnostics(monkeypatch):
    path=str(Path(model.completion.completion.__file__).absolute());pins={path:model.base.sha(path)}
    previous=dict(cost={'host':164},updates=2,operation={'targets':2027},async_diagnostic_policy='same',source_sha256=pins)
    control=dict(passed=True,all_original_per_update_finite_Adam_SHA_change_replica_and_gradient_file_checks_retained=True,measured_loop_MFU_percent=50.1)
    witness=dict(passed=True,all768_real_end_event_DtoH_CPU_bounds_and_owning_devices_passed=True,source_sha256=dict(pins))
    refs={'previous':previous,'control':control,'witness':witness}
    monkeypatch.setattr(model.parent.pilot.parent.parent.parent,'reference',lambda record:refs[record])
    monkeypatch.setattr(model.parent,'validate_plan',lambda plan:{**plan,'_checkpoint_identity_verified':True})
    plan={**previous,'completion_control_plan':'previous','completion_control_readout':'control','fresh_completion_witness':'witness'}
    assert model.validate_plan(plan)['_checkpoint_identity_verified']
    for key,value in [('cost',{'host':165}),('updates',3),('async_diagnostic_policy','omit_files')]:
        with pytest.raises(AssertionError):model.validate_plan({**plan,key:value})
    control['measured_loop_MFU_percent']=49.9
    with pytest.raises(AssertionError,match='below50'):model.validate_plan(plan)
    control['measured_loop_MFU_percent']=50.1;witness['source_sha256'][path]='untested'
    with pytest.raises(AssertionError,match='actual GPU witness'):model.validate_plan(plan)
