import pytest

from benchmarks.training_perf import large_sft_fresh_model_readout as audit


def test_original_deep_work_and_storage_audit_is_preserved():
    original=audit.legacy.audit_source();fresh=audit.audit_source()
    assert fresh.replace("reference=plan['first_gradient_reference'] if repetition<2 else None",
        "reference=plan['reference_gradient_norms'][repetition]",1)==original
    compile(fresh,'fresh_deep_work_audit','exec')


def test_trajectory_failure_remains_diagnostic_but_finite_is_mandatory():
    plan=dict(first_gradient_reference=2.)
    row=dict(reference_grad_norm=2.,adapter_grad_norm=4.)
    result=dict(gradient_trajectory_diagnostics=[dict(repetition=0,actual_norm=4.,reference_norm=2.,
        diagnostic_only=True,relative_error=1.,original_gate_passed=False)])
    audit.check_trajectory(plan,result,row,0)
    with pytest.raises(AssertionError):audit.check_trajectory(plan,result,{**row,'adapter_grad_norm':float('inf')},0)
