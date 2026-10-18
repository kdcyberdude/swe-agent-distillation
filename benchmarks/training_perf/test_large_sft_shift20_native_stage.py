import pytest

from benchmarks.training_perf import large_sft_shift20_native_stage as worker


def test_only_range_table_changes_in_original_native_validation():
    original=worker.stage.validate_plan
    assert worker.native_validate.__code__ is original.__code__
    assert all(worker.native_validate.__globals__[k] is v for k,v in original.__globals__.items() if k!='STAGES')
    assert worker.STAGES=={0:(9,21),3:(21,29)}
    assert list(range(9,21))+list(range(21,29))==list(range(9,29))


@pytest.mark.parametrize('card,cap',[(0,28),(3,22)])
def test_original_cap_and_bounds_are_enforced_before_native_control(monkeypatch,card,cap):
    calls=[]
    monkeypatch.setattr(worker,'native_validate',lambda p:calls.append(p))
    plan=dict(shift_local20_to_GPU0_native_control=True,physical_gpu=card,GPU_cap_bytes=cap*2**30,
        worker_seconds=600,host_bound_GiB=64)
    assert worker.validate_plan(plan) is plan
    assert calls==[{**plan,'worker_seconds':360}]
    with pytest.raises(AssertionError):worker.validate_plan({**plan,'GPU_cap_bytes':(cap+1)*2**30})
