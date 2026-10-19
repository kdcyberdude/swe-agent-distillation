import pytest

from benchmarks.training_perf import large_sft_token_pipeline_loss_readout as candidate
from benchmarks.training_perf.test_large_sft_token_pipeline_readout import fixture


def losses_fixture():
    plan,results=fixture()
    plan.update(reference_loss_relative_tolerance=.05,reference_global_loss_contributions=[[1.]*6 for _ in range(3)])
    return plan,results


def test_native_losses_preserve_the_original_complete_loop_and_useful_work_audit():
    plan,results=losses_fixture();report=candidate.validate_results(plan,results)
    assert report['all18_native_masked_document_losses_within5percent'] and report['maximum_masked_loss_relative_error']==0
    assert report['measured_loop_seconds']==125 and report['includes_between_update_reporting_in_measured_loop']
    results[2]['rows'][1]['documents'][0]['execution']['layers'][0]['value_cache']['total_tokens']=32212
    with pytest.raises(AssertionError):candidate.validate_results(plan,results)


def test_opposite_document_loss_errors_cannot_cancel_in_the_global_objective():
    plan,results=losses_fixture()
    results[5]['rows'][2]['global_loss_contributions'][:2]=[1.1,.9]
    assert sum(results[5]['rows'][2]['global_loss_contributions'])==6
    with pytest.raises(AssertionError,match='masked document-loss'):candidate.validate_results(plan,results)


@pytest.mark.parametrize('corruption',['missing_document','nonfinite','changed_denominator','relaxed_tolerance'])
def test_missing_or_invalid_native_loss_contract_fails_closed(corruption):
    plan,results=losses_fixture()
    if corruption=='missing_document':plan['reference_global_loss_contributions'][0].pop()
    elif corruption=='nonfinite':results[5]['rows'][0]['global_loss_contributions'][0]=float('nan')
    elif corruption=='changed_denominator':results[5]['rows'][1]['global_loss_contributions']=[6.]*6
    else:plan['reference_loss_relative_tolerance']=.06
    with pytest.raises(AssertionError):candidate.validate_results(plan,results)
