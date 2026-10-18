"""Preserve original BF16 operands, shared-KV strides and ragged launch bounds."""
from types import SimpleNamespace

from benchmarks.training_perf import small_sft_query_resident_fit as candidate


def test_original_operands_and_abi_with_only_key_columns_reduced(monkeypatch):
    records = []
    token = object()

    class Kernel:
        def __getitem__(self,grid):
            def launch(*args,**kwargs):
                records.append((grid,args,kwargs))
                return token
            return launch

    def tensor(strides):
        return SimpleNamespace(shape=(1,32212,8,512),device='cuda',stride=lambda:strides)

    q,k,v = tensor((131940352,4096,512,1)),tensor((16492544,512,0,1)),tensor((16492544,512,0,1))
    torch = SimpleNamespace(bfloat16='bf16',float32='f32',empty=lambda shape,**kw:SimpleNamespace(shape=shape,**kw))
    monkeypatch.setattr(candidate,'kernel',Kernel)
    output,lse,launch = candidate.forward(torch,q,k,v,case='resident_query_fit')
    grid,args,options = records[0]
    assert grid == (504,8) and args[:3] == (q,k,v)
    assert args[3:6] == (output,lse,32212)
    assert args[6:] == (4096,512,512,0,512,0,64,16,64)
    assert options == dict(num_warps=8,num_stages=1,enable_fp_fusion=False)
    assert output.shape == (1,32212,8,512) and output.dtype == 'bf16'
    assert lse.shape == (1,8,32212) and lse.dtype == 'f32' and launch is token
