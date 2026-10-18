import pytest

from benchmarks.training_perf import large_sft_marlin_fused_vjp_probe as worker


@pytest.mark.parametrize('field,value',(('finite',False),('relative_L2',.00501),
    ('max_representation_excess_over_RMS',.02001),('significant_outlier_count',1)))
def test_any_original_fp64_policy_failure_rejects_candidate(field,value):
    good=dict(finite=True,relative_L2=.005,max_representation_excess_over_RMS=.02,significant_outlier_count=0)
    assert worker.accurate({'native':good,'fused':good})
    assert not worker.accurate({'native':good,'fused':{**good,field:value}})


@pytest.mark.parametrize('field,value',(('devices',[3,6]),('worker_seconds',181),('GPU_cap_bytes',7*2**30),
    ('updates',1),('rows',[1024]),('policy',{})))
def test_unbounded_or_changed_operation_plan_rejects_before_capture_access(field,value):
    plan=dict(devices=[3,0],worker_seconds=180,GPU_cap_bytes=6*2**30,host_bound_GiB=8,
        updates=0,policy=worker.POLICY,rows=[468,1024],minimum_shortlist_speedup=1.05,captures=[])
    plan[field]=value
    with pytest.raises(AssertionError):worker.validate_plan(plan)
