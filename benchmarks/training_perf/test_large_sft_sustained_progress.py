from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_sustained_progress as worker


def records(repetition=1,stop=701):
    return [dict(rank=rank,repetition=repetition,first_update_start=100+rank,
        completed_update_stop=stop+rank) for rank in range(6)]


def test_rank0_elapsed_is_insufficient_for_common_window():
    rows=records(stop=701)
    assert rows[0]['completed_update_stop']-rows[0]['first_update_start']>600
    proof=worker.common_interval(rows)
    assert proof['common_postwarm_seconds']==596 and not proof['all6_cover_same600_seconds']
    assert worker.common_interval(records(stop=705))['all6_cover_same600_seconds']


@pytest.mark.parametrize('mutation',('duplicate','mixed_update','nonfinite','no_overlap'))
def test_invalid_or_partial_rank_clock_evidence_rejects(mutation):
    rows=records()
    if mutation=='duplicate':rows[-1]['rank']=0
    elif mutation=='mixed_update':rows[-1]['repetition']=2
    elif mutation=='nonfinite':rows[-1]['completed_update_stop']=float('nan')
    else:rows[-1].update(first_update_start=999,completed_update_stop=1000)
    with pytest.raises(AssertionError):worker.common_interval(rows)


def test_actual_collective_control_keeps_ingress_and_advances_complete_updates():
    report={};gathered=records(stop=150)
    def gather(output,local):
        assert local==gathered[3];output[:]=gathered
    rows=[dict(repetition=0,warmup=True),dict(repetition=1,warmup=False,start_monotonic_seconds=103,stop_monotonic_seconds=153)]
    scope=dict(rank=3,repetition=1,rows=rows,report=report,dist=SimpleNamespace(all_gather_object=gather))
    assert not worker.completed_update(scope)
    gathered=records(repetition=2,stop=706);scope['repetition']=2
    rows.append(dict(repetition=2,warmup=False,stop_monotonic_seconds=709))
    assert worker.completed_update(scope)
    assert len(report['sustained_common_coverage'])==2
    gathered=records(repetition=3,stop=800);gathered[-1]['first_update_start']=106
    scope['repetition']=3;rows.append(dict(repetition=3,warmup=False,stop_monotonic_seconds=803))
    with pytest.raises(AssertionError,match='ingress changed'):worker.completed_update(scope)


def test_maximum_update_bound_cannot_turn_short_run_into_success():
    gathered=records(repetition=worker.MAX_UPDATES,stop=200)
    def gather(output,local):output[:]=gathered
    history=[dict(start_monotonic_seconds=105,stop_monotonic_seconds=199)]*(worker.MAX_UPDATES-1)
    rows=[dict(repetition=0,warmup=True),dict(repetition=1,warmup=False,start_monotonic_seconds=100)]
    rows.extend(dict(repetition=i,warmup=False,stop_monotonic_seconds=200) for i in range(2,worker.MAX_UPDATES+1))
    scope=dict(rank=0,repetition=worker.MAX_UPDATES,rows=rows,report=dict(sustained_common_coverage=history),dist=SimpleNamespace(all_gather_object=gather))
    with pytest.raises(AssertionError,match='did not reach600seconds'):worker.completed_update(scope)
