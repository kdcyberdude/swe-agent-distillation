import pytest
from benchmarks.training_perf import large_sft_whole_job_energy as whole


def fixture():
    uuids=[f'GPU-{rank}' for rank in range(6)]
    def record(rank,seconds,joules):
        return dict(gpu=rank,uuid=uuids[rank],before_ns=int(seconds*1e9)-1,after_ns=int(seconds*1e9)+1,millijoules=int(joules*1000))
    records=[record(rank,seconds,joules) for seconds,joules in ((1,10),(3,30),(9,90)) for rank in range(6)]
    tail=[record(rank,11,110) for rank in range(6)]
    return dict(job_start_ns=2_000_000_000),dict(seconds=8.,passed=True,energy_capture_error=None,exit_codes=[0]),uuids,records,tail


def test_post_receipt_samples_conservatively_bracket_all_whole_job_energy():
    launch,summary,uuids,records,tail=fixture()
    report=whole.interval(launch,summary,uuids,records,tail)
    assert report['end_upper_ns']==10_000_000_000 and report['seconds']==8.
    assert report['energy']['boundary_brackets_complete'] and not report['actual_runtime_and_quality_qualified']


def test_missing_tail_cannot_claim_complete_whole_job_energy():
    launch,summary,uuids,records,tail=fixture()
    with pytest.raises(AssertionError):whole.interval(launch,summary,uuids,records,[{**row,'before_ns':9_000_000_000} for row in tail])
    with pytest.raises(AssertionError):whole.end_upper(launch,{**summary,'exit_codes':[1]})


def test_counter_reset_is_rejected_instead_of_reported_as_energy_saving():
    launch,summary,uuids,records,tail=fixture()
    with pytest.raises((AssertionError,ValueError)):
        whole.interval(launch,summary,uuids,records,[{**row,'millijoules':0} for row in tail])
