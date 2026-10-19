import pytest
import torch

from benchmarks.training_perf import large_sft_BF16_VJP_tiles as m
from benchmarks.training_perf import large_sft_BF16_VJP_tiles_probe as probe


def test_only_launch_geometry_changes_and_each_bound_operation_keeps_its_own_configuration(monkeypatch):
    seen=[]
    class Kernel:
        def __getitem__(self,grid):
            def launch(a,b,c,*args,**kw):
                seen.append((grid,args,kw,a.dtype,b.dtype,c.dtype))
                c.copy_((a.float()@b.float()).to(c.dtype))
            return launch
    monkeypatch.setattr(m.parent.parent,'kernel',lambda:Kernel())
    a=torch.ones((3,5),dtype=torch.bfloat16);b=torch.ones((5,7),dtype=torch.bfloat16)
    for config in m.CONFIGS:
        operation=m.operation(config)
        assert operation.__code__ is m.parent.matmul.__code__
        assert operation.__globals__['CONFIGS']=={config[:3]:config[3:]}
        result=operation(torch,a,b,None,tile=config[:3])
        assert result.dtype==torch.bfloat16 and torch.equal(result,torch.full((3,7),5,dtype=torch.bfloat16))
        options=seen[-1][2]
        assert (options['BM'],options['NN'],options['KK'],options['num_warps'],options['num_stages'])==config
        assert not options['enable_fp_fusion'] and not options['enable_reflect_ftz']
    assert m.operation(m.CONFIGS[0]).__globals__['CONFIGS']=={m.CONFIGS[0][:3]:m.CONFIGS[0][3:]}
    with pytest.raises(AssertionError):m.operation((64,128,32,4,0))


def test_fixed_accuracy_policy_rejects_outliers_nonfinite_and_each_unchanged_limit():
    check=dict(finite=True,relative_L2=.005,max_representation_excess_over_RMS=.02,significant_outlier_count=0)
    assert probe.passed(check)
    for key,value in (('finite',False),('relative_L2',.00501),('max_representation_excess_over_RMS',.02001),('significant_outlier_count',1)):
        assert not probe.passed({**check,key:value})
