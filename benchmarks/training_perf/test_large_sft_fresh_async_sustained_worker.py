from types import SimpleNamespace
import pytest
from benchmarks.training_perf import large_sft_fresh_async_sustained_worker as model


def test_long_source_preserves_same_arithmetic_all_diagnostics_and_real_execution_observer():
    source=model.source()
    for before,after in reversed(model.SEAMS):source=source.replace(after,before,1)
    assert source==model.diagnostic.source()
    for key in ('_resident','schedule','_record_optimizer','_record_stage_profile','_capture_before','_poll_diagnostics'):
        assert model.worker.__globals__[key] is model.parent.worker.__globals__[key]
    assert model.make_execution.__code__ is model.parent.make_execution.__code__
    assert model.native_execution.__code__ is model.native_wrapper.__code__
    assert model.native_execution.__globals__['execute'] is model.execute
    assert model.execute.__code__ is model.native_execute.__code__
    assert model.execute.__globals__['training'].Overlap is model.Overlap
    assert model.execute.__globals__['GPU_MLP']==model.native_execute.__globals__['GPU_MLP']
    assert model.Overlap.close is model.stopping.close_native
    assert model.rank_main.__globals__['bound_outer'] is model.bound_outer
    assert model.bound_outer.__globals__['bound_rank'] is model.bound_rank
    assert model.bound_rank.__globals__['owned_rank'] is model.owned_rank
    assert model.owned_rank.__globals__['_worker'] is model.worker
    assert not hasattr(model,'main')


def test_both_seeds_require_exact_all_adapter_initial_bytes(monkeypatch):
    audit=dict(parameters=220,adapter_elements=43827200,seed7_all_six_actual_model_initial_adapters_match=True,
        seed11_CPU_repeated_bytes_exact=True,seed7_CPU_initial_adapter_sha256='seven',seed11_CPU_initial_adapter_sha256='eleven')
    monkeypatch.setattr(model,'reference',lambda record:audit)
    for seed,value in ((7,'seven'),(11,'eleven')):
        scope=dict(plan=dict(seed=seed,matched_initial_adapter_CPU_audit='audit'),initial_digest=value,report={})
        model.initial(scope);assert scope['report']['matched_initial_adapter']['all220_initial_adapter_bytes_match']
        scope['initial_digest']='wrong'
        with pytest.raises(AssertionError):model.initial(scope)


def test_every_long_update_requires_hash_file_and_finite_closure_without_fixed_three_limit(monkeypatch):
    records=[dict(repetition=i) for i in range(14)];report=dict(optimizer_update_evidence=[],owned_document_gradients=[],optimizer_finite_checks=[{}]*14)
    monkeypatch.setattr(model.diagnostic,'helper',lambda scope:SimpleNamespace(finish=lambda:dict(records=records,closed=True)))
    def apply(actual,values):
        assert actual is report and values==records
        report['optimizer_update_evidence'].extend(values);report['owned_document_gradients'].extend(values)
    monkeypatch.setattr(model.diagnostic,'apply_records',apply)
    model.finish(dict(report=report,repetition=13));assert report['async_diagnostics']['closed']
    assert report['async_diagnostics_closure_monotonic_ns']>0
