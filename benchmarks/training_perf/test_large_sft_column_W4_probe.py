import pytest

from benchmarks.training_perf import large_sft_column_W4_probe as probe


def plan():
    return dict(devices=[3,0],worker_seconds=120,GPU_cap_bytes=6*2**30,host_bound_GiB=8,
        policy=probe.POLICY,updates=0,seed=7,tiles=[[64,128,32],[128,128,64]],cases=['gate_up','down'],
        rows=1024,FP64_rows=[0,1,127,128,511,1023],minimum_forward_speedup=1.10,minimum_decoder_speedup=1.05,
        source_sha256={},checkpoint_identity={})


def test_fixed_proxy_bounds_policy_and_checkpoint_checked_before_GPU(monkeypatch):
    checked=[];monkeypatch.setattr(probe.diagnostics,'verify_checkpoint',lambda record:checked.append(record) or 'checked')
    assert probe.validate_plan(plan())=='checked' and checked==[{}]
    for key,value in [('devices',[3,6]),('updates',1),('rows',2048),('worker_seconds',121),
            ('GPU_cap_bytes',7*2**30),('minimum_forward_speedup',1.01),('policy',{})]:
        altered=plan();altered[key]=value
        with pytest.raises(AssertionError):probe.validate_plan(altered)
    assert checked==[{}]


def test_original_numerical_gates_reject_finite_L2_excess_and_outlier_failures():
    passed=dict(finite=True,relative_L2=.004,max_representation_excess_over_RMS=.019,significant_outlier_count=0)
    assert probe.acceptable(passed)
    for key,value in [('finite',False),('relative_L2',.0051),('max_representation_excess_over_RMS',.0201),('significant_outlier_count',1)]:
        assert not probe.acceptable({**passed,key:value})
