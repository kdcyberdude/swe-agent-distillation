import pytest
import torch
from benchmarks.training_perf import large_sft_fresh_VJP_launch_configs as candidate


def test_launch_candidates_preserve_original_matrix_code_and_kernel_with_fixed_settings():
    assert len(candidate.CONFIGS)==4 and candidate.CONFIGS['original64_s3']==(64,128,32,4,3)
    for name,value in candidate.CONFIGS.items():
        call=candidate.CALLS[name]
        assert call.__code__ is candidate.parent.matmul.__code__
        assert call.__globals__['parent'] is candidate.parent.parent
        assert call.__globals__['CONFIGS']=={value[:3]:value[3:]}


def test_all_candidates_keep_bf16_output_fp32_kernel_and_original_precision_flags(monkeypatch):
    launches=[]
    class Kernel:
        def __getitem__(self,grid):
            return lambda *args,**kwargs:launches.append(dict(grid=grid,args=args,kwargs=kwargs))
    monkeypatch.setattr(candidate.parent.parent,'kernel',lambda:Kernel())
    left=torch.ones((3,64),dtype=torch.bfloat16);right=torch.ones((64,512),dtype=torch.bfloat16)
    for config,value in candidate.CONFIGS.items():
        result=candidate.matmul(torch,left,right,config=config)
        assert result.shape==(3,512) and result.dtype==torch.bfloat16 and result.device.type=='cpu'
        actual=launches[-1]['kwargs']
        assert (actual['BM'],actual['NN'],actual['KK'],actual['num_warps'],actual['num_stages'])==value
        assert actual['GROUP']==8 and actual['enable_fp_fusion'] is False and actual['enable_reflect_ftz'] is False
    with pytest.raises(KeyError):candidate.matmul(torch,left,right,config='unqualified')
    with pytest.raises(AssertionError):candidate.matmul(torch,left.float(),right.float(),config='original64_s3')
