import pytest

from audit_prefill_coalesced_history import verify_cadence


@pytest.mark.parametrize('fault',[None,'changed_eligibility','dropped_empty','shortened_cadence'])
def test_independent_empty_step_and_six_step_cadence_contract(fault):
    native=[dict(phase='mixed6',scheduled={},total_tokens=0),dict(phase='mixed6',scheduled={'a':1,'b':1},total_tokens=2,
        token_state_before={'a':dict(computed=2,prompt=2),'b':dict(computed=2,prompt=2)})]
    rows=[dict(phase='mixed6',step=1,scheduled={},total_tokens=0,coalesced_empty=True,effective_token_budget=0,
        ready_request_ids=['a'],later_request_ids=['b'],consecutive_coalesced_empty_steps=1,
        next_decode_eligible_before=dict(a=1,b=2),next_decode_eligible_after=dict(a=1,b=2)),
        dict(phase='mixed6',step=2,scheduled={'a':1,'b':1},total_tokens=2,coalesced_empty=False,effective_token_budget=1024,
            next_decode_eligible_before=dict(a=1,b=2),next_decode_eligible_after=dict(a=8,b=8))]
    if fault=='changed_eligibility':rows[0]['next_decode_eligible_after']['b']=1
    if fault=='dropped_empty':native.pop(0)
    if fault=='shortened_cadence':rows[1]['next_decode_eligible_after']['b']=7
    if fault:
        with pytest.raises(AssertionError):verify_cadence(native,rows)
    else:assert verify_cadence(native,rows)['coalesced_native_empty_steps']==1
