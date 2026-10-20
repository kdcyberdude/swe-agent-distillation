import inspect
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from benchmarks.training_perf import large_sft_fresh_async_diagnostic_model as model
from benchmarks.training_perf import large_sft_fresh_async_diagnostic_readout as reader


def test_async_seams_preserve_all_training_math_finite_checks_and_owned_file_metadata():
    actual=model.source()
    for before,after in reversed(model.SEAMS):actual=actual.replace(after,before,1)
    assert actual==model.pilot.parent.source()
    assert model.optimizer_source().replace(model.OPTIMIZER_AFTER,model.OPTIMIZER_BEFORE,1)==inspect.getsource(model.raw_optimizer)
    assert model.profile_source().replace(model.PROFILE_AFTER,model.PROFILE_BEFORE,1)==inspect.getsource(model.inner_profile)
    for key in ('_resident','_make_execution','schedule','_record_trajectory','_record_allocator'):
        assert model.worker.__globals__[key] is model.pilot.worker.__globals__[key]
    assert model.record_profile.__code__ is model.raw_profile.__code__
    source=model.source();assert source.index('_finish_diagnostics(locals())')<source.index('report.update(complete=True')
    assert 'save_file' not in model.profile_source()


def test_every_adapter_and_moment_and_adam_step_is_checked_before_snapshot(monkeypatch):
    parameters=[torch.nn.Parameter(torch.zeros((32,2),dtype=torch.bfloat16)) for _ in range(220)]
    states={p:dict(step=torch.tensor(1.),exp_avg=torch.zeros_like(p),exp_avg_sq=torch.ones_like(p)) for p in parameters}
    scope=dict(torch=torch,parameters=parameters,optimizer=SimpleNamespace(state=states),repetition=0)
    calls=[];monkeypatch.setitem(model.record_optimizer.__globals__,'_capture_after',lambda actual:calls.append(actual))
    model.record_optimizer(scope);assert calls==[scope]
    last=parameters[-1];states[last]['exp_avg'][0,0]=float('nan')
    with pytest.raises(AssertionError,match='moment'):model.record_optimizer(scope)
    states[last]['exp_avg'].zero_();states[last]['step']=torch.tensor(2.)
    with pytest.raises(AssertionError):model.record_optimizer(scope)
    states[last]['step']=torch.tensor(1.)
    with torch.no_grad():last[0,0]=float('nan')
    with pytest.raises(AssertionError,match='adapter'):model.record_optimizer(scope)
    assert calls==[scope]


def test_closed_reader_keeps_original_real_relay_archive_checks_and_full_diagnostics():
    assert reader.validate_results.__code__ is reader.parent.validate_results.__code__
    assert reader.validate_results.__globals__['model'].validate_plan is reader.closed_validate
    assert reader.closed_validate.__globals__['pilot'].validate_plan is reader.parent.closed_validate
    assert reader.read_model.__globals__['validate_results'] is reader.validate_results
    assert reader.reader_model.parent is reader.parent.reader_model.parent


def test_admission_rejects_any_math_or_bound_drift_and_unproven_snapshot_witness(monkeypatch):
    previous=dict(cost={'host':164},operation={'targets':2027},updates=2,source_sha256={},schema='old')
    path=str(Path(model.diagnostics.__file__).absolute())
    witness=dict(passed=True,all6_current_stream_snapshots_event_reads_SHA_and_files_verified=True,native_SFT_work_executed=False,
        model_overhead_qualified=False,job='job')
    refs={'previous':previous,'control':dict(passed=True,all_three_actual_updates_finite_and_identical_across_ranks=True),
        'witness':witness,'job':dict(source_sha256={path:model.base.sha(path)})}
    monkeypatch.setattr(model.pilot.parent.parent.parent,'reference',lambda record:refs[record])
    monkeypatch.setattr(model.pilot,'validate_plan',lambda plan:{**plan,'_checkpoint_identity_verified':True})
    plan=dict(**previous,async_control_plan='previous',async_control_readout='control',async_diagnostic_witness='witness',
        async_diagnostic_policy='two_pinned_slots_current_stream_events_all_SHA_and_owned_files_required')
    assert model.validate_plan(plan)['_checkpoint_identity_verified']
    for key,value in [('cost',{'host':192}),('operation',{'targets':2028}),('updates',3)]:
        with pytest.raises(AssertionError):model.validate_plan({**plan,key:value})
    witness['passed']=False
    with pytest.raises(AssertionError):model.validate_plan(plan)
