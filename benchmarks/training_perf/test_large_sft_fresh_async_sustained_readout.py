import inspect
from benchmarks.training_perf import large_sft_fresh_async_sustained_readout as reader


def test_all_original_deep_and_async_checks_are_retained_with_only_update_count_generalized():
    for original,changed,seams in ((reader.short.validate_results.__globals__['audit_source'](),reader.audit_source(),reader.CORE_SEAMS),
        (reader.short.source(),reader.source(),reader.DEEP_SEAMS),
        (inspect.getsource(reader.parent.parent.closed),reader.async_source(),reader.ASYNC_SEAMS)):
        for before,after,count in reversed(seams):changed=changed.replace(after,before,count)
        assert changed==original
    assert reader.validate_results.__globals__['model'].validate_plan is reader.closed_validate
    assert reader.closed_validate.__globals__['validate_pilot'] is reader.parent.closed_validate
    assert reader.read_model.__globals__['validate_results'] is reader.validate_results
    assert reader.read_async.__globals__['read_model'] is reader.read_model


def test_seed11_trajectory_diagnostics_do_not_invent_native_references():
    plan=dict(seed=11,first_gradient_reference=2.)
    row=dict(adapter_grad_norm=3.,reference_grad_norm=None)
    result=dict(gradient_trajectory_diagnostics=[dict(repetition=0,actual_norm=3.,reference_norm=None,diagnostic_only=True)])
    reader.check_trajectory(plan,result,row,0)
