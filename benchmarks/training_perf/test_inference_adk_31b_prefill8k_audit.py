import pytest

from inference_adk_31b_prefill8k_audit import budget_witness


@pytest.mark.parametrize('rows,valid,actual',[
    ([],False,0),
    ([dict(phase='isolated6',isolated=True,total_tokens=2048,token_budget=8192)],True,0),
    ([dict(phase='isolated6',isolated=True,total_tokens=8192,token_budget=8192)],True,1),
    ([dict(phase='native_before',isolated=False,total_tokens=8192,token_budget=8192)],False,0),
])
def test_configured_capacity_cannot_replace_actual_useful_8K_work(rows,valid,actual):
    result=budget_witness(rows)
    assert result['actual_budget_invariants']==valid
    assert result['actual8192_candidate_batches']==actual
