import pytest
import torch
from benchmarks.training_perf import large_sft_marlin_margin_probe as probe


def test_fixed_FP64_gate_rejects_one_significant_outlier_and_nonfinite():
    reference=torch.ones((100,100),dtype=torch.float64)
    assert probe.errors(torch,reference.bfloat16(),reference)['passed']
    changed=reference.clone();changed[0,0]=1.1
    report=probe.errors(torch,changed,reference)
    assert report['relative_L2']<.01 and report['significant_outliers']==1 and not report['passed']
    changed[0,0]=torch.inf
    assert not probe.errors(torch,changed,reference)['passed']


def test_zero_reference_and_resource_contract():
    zero=torch.zeros(4,dtype=torch.float64)
    assert probe.errors(torch,zero,zero)['passed']
    assert not probe.errors(torch,torch.ones(4),zero)['passed']
    plan=dict(physical_gpu=3,layer=20,rows=1024,pairs=12,SM_counts=[128,124],worker_seconds=180,
        sleep_cycles=60_000_000,GPU_UUIDs=list(range(6)),relative_L2_limit=.01,outlier_RMS=.05,outlier_relative=.02)
    assert probe.validate_plan(plan) is plan
    for key,value in (('physical_gpu',6),('rows',32768),('SM_counts',[128,120]),('relative_L2_limit',.02)):
        with pytest.raises(AssertionError):probe.validate_plan({**plan,key:value})
