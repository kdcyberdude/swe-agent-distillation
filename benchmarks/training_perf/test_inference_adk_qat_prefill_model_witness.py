import copy
import pytest
from inference_adk_qat_prefill_model_witness import CASES,compare


def replies():
    return [dict(case=name,cap=cap,temperature=temp,top_p=p,seed=42,prompt_tokens=12120,
        cached_tokens=0,output_token_ids=[5],finish_reason='length') for name,cap,temp,p in CASES]


def test_comparison_requires_every_actual_case_and_reports_a_changed_answer():
    control=replies();candidate=copy.deepcopy(control)
    assert compare(control,candidate)['passed']
    candidate[-1]['output_token_ids']=[6]
    assert not compare(control,candidate)['passed']


@pytest.mark.parametrize('change',['missing','duplicate','empty','sampling','too_long'])
def test_invalid_or_unmatched_witness_cannot_pass(change):
    rows=replies()
    if change=='missing':rows.pop()
    elif change=='duplicate':rows[1]['case']=rows[0]['case']
    elif change=='empty':rows[0]['output_token_ids']=[]
    elif change=='sampling':rows[-1]['temperature']=0.
    else:rows[1]['output_token_ids']=[5,6]
    with pytest.raises(ValueError):compare(rows,replies())
