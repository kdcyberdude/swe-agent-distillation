import pytest

from inference_adk_mtp_work import work


def counters(iterations=10,tokens=40,accepted=20,positions=(8,6,4,2)):
    result={f'vllm:{name}_total{{engine="0"}}':value for name,value in [
        ('spec_decode_num_drafts',iterations),('spec_decode_num_draft_tokens',tokens),
        ('spec_decode_num_accepted_tokens',accepted)]}
    result.update({f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{engine="0",position="{i}"}}':v
                   for i,v in enumerate(positions)})
    return result


def test_uses_counter_differences_and_ignores_created_gauges():
    before=counters();after={k:2*v for k,v in before.items()};after['vllm:spec_decode_num_drafts_created{engine="0"}']=-1
    assert work(before,after)==dict(draft_iterations=10,draft_tokens=40,accepted_tokens=20,accepted_per_position=[8,6,4,2])


@pytest.mark.parametrize('fault',['reset','nonfinite','fractional','missing_position','lost_label','sum','order','too_many_tokens','no_work'])
def test_rejects_unusable_or_inconsistent_actual_work(fault):
    before={};after=counters()
    if fault=='reset':before=counters(iterations=11)
    elif fault=='nonfinite':after=counters(tokens=float('nan'))
    elif fault=='fractional':after=counters(iterations=10.5)
    elif fault=='missing_position':after.pop('vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="3"}')
    elif fault=='lost_label':before['vllm:spec_decode_num_drafts_total{engine="1"}']=1
    elif fault=='sum':after=counters(accepted=19)
    elif fault=='order':after=counters(positions=(4,8,6,2))
    elif fault=='too_many_tokens':after=counters(tokens=41)
    else:after=counters(iterations=0,tokens=0,accepted=0,positions=(0,0,0,0))
    with pytest.raises(ValueError):work(before,after)
