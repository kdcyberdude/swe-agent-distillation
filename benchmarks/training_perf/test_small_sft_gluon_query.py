"""Launch contract checks before offline compilation or CUDA execution."""
from types import SimpleNamespace
import pytest
try:
    from . import small_sft_gluon_query as candidate
except ImportError:
    import small_sft_gluon_query as candidate


def test_ragged_shared_key_launch_preserves_strides(monkeypatch,expected_grid=(1007,8)):
    calls = []
    class Launch:
        def __getitem__(self,grid):
            def run(*args,**kwargs):
                calls.append((grid,args,kwargs))
                return 'compiled'
            return run
    class Tensor:
        ndim = 4
        shape = (1,32212,8,512)
        dtype = 'bf16'
        device = 'cuda'
        def __init__(self,strides):self.strides = strides
        def stride(self,dim=None):return self.strides if dim is None else self.strides[dim]
    torch = SimpleNamespace(bfloat16='bf16',float32='fp32',empty=lambda shape,**kw:(shape,kw))
    monkeypatch.setattr(candidate,'kernel',Launch())
    q,k,v = Tensor((131940352,4096,512,1)),Tensor((16492544,512,0,1)),Tensor((16492544,512,0,1))
    output,lse,compiled = candidate.forward(torch,q,k,v)
    grid,args,options = calls[0]
    assert grid==expected_grid and args[:3]==(q,k,v)
    assert args[5:]==(32212,4096,512,512,0,512,0)
    assert output[0]==q.shape and lse[0]==(1,8,32212) and compiled=='compiled'
    assert options==dict(num_warps=8,num_stages=1,enable_fp_fusion=False)


def test_wrong_heads_rejected_before_allocation():
    torch = SimpleNamespace(bfloat16='bf16')
    tensor = SimpleNamespace(ndim=4,shape=(1,32212,1,512))
    with pytest.raises(ValueError,match='BSHD8'):
        candidate.forward(torch,tensor,tensor,tensor)
