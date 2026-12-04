import pytest

from inference_31b_progress_windows import PEAK,SECOND,sustained600,window


def fixture(delta=0):
    per_request=PEAK*60//2+delta
    ledger=dict(projections_per_query=per_request,head_per_sample=0,attention=[],
        gdn_matrix_per_query=0,gdn_conv_channels=0,gdn_conv_kernel=0)
    entries=[];starts={};finishes={}
    for i in range(10):
        key=str(i);begin=(60*i+1)*SECOND;end=begin+SECOND
        starts[key]=dict(model_started_ns=begin,prompt_tokens=1,parameters=dict(max_tokens=1))
        finishes[key]=dict(finished_ns=end,usage=dict(prompt_tokens=1,completion_tokens=1,
            prompt_tokens_details=dict(cached_tokens=0)))
        entries.append(dict(request_id=key,step=i,begin_ns=begin,end_ns=end,
            useful_FLOPs=per_request,prefill_tokens=1,decode_queries=0))
    return entries,starts,finishes,ledger


@pytest.mark.parametrize('delta,passed',[(-1,False),(0,False),(1,True)])
def test_strict_integer_threshold_in_all_ten_minutes(delta,passed):
    result=sustained600(*fixture(delta),0,600*SECOND)
    assert len(result['minute_windows'])==10
    assert result['accepted_work_600_and_all_ten_lower_bounds_above_50'] is passed
    assert result['all_ten_lower_bounds_above_50'] is passed
    assert result['final_goal_complete'] is False and result['hardware_coverage_qualified'] is False


def test_good_average_does_not_hide_a_bad_minute():
    entries,starts,finishes,ledger=fixture(PEAK*60//2)
    entries.pop(4);starts.pop('4');finishes.pop('4')
    result=sustained600(entries,starts,finishes,ledger,0,600*SECOND)
    assert result['strict_lower_above_50'] and not result['all_ten_lower_bounds_above_50']
    assert not result['accepted_work_600_and_all_ten_lower_bounds_above_50']


@pytest.mark.parametrize('end',[120*SECOND,599*SECOND,600*SECOND-1,600*SECOND+1])
def test_short_or_shifted_deadline_cannot_qualify(end):
    with pytest.raises(AssertionError):sustained600(*fixture(),0,end)


def test_boundary_step_is_not_prorated_or_credited_twice_in_lower():
    ledger=fixture()[3];n=ledger['projections_per_query']
    starts={'x':dict(model_started_ns=59*SECOND,prompt_tokens=2,parameters=dict(max_tokens=1))}
    finishes={'x':dict(finished_ns=62*SECOND,usage=dict(prompt_tokens=2,completion_tokens=1,prompt_tokens_details=dict(cached_tokens=0)))}
    entries=[dict(request_id='x',step=1,begin_ns=59*SECOND,end_ns=61*SECOND,useful_FLOPs=n,prefill_tokens=1,decode_queries=0),
        dict(request_id='x',step=2,begin_ns=61*SECOND,end_ns=62*SECOND,useful_FLOPs=n,prefill_tokens=1,decode_queries=0)]
    result=sustained600(entries,starts,finishes,ledger,0,600*SECOND)
    assert result['step_work_bounds']['useful_FLOPs_lower']==2*n
    first,second=result['minute_windows'][:2]
    assert first['step_work_bounds']['useful_FLOPs_lower']==0
    assert first['step_work_bounds']['useful_FLOPs_upper_completed_API']==n
    assert second['step_work_bounds']['useful_FLOPs_lower']==n
    assert second['step_work_bounds']['useful_FLOPs_upper_completed_API']==2*n


def test_work_outside_original_call_bounds_is_rejected():
    entries,starts,finishes,ledger=fixture()
    entries[0]['useful_FLOPs']*=100
    with pytest.raises(AssertionError):window(entries,starts,finishes,ledger,0,60*SECOND)
