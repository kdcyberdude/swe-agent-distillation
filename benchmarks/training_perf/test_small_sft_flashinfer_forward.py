"""Native strides, GQA identity, scale and LSE units before backend compilation."""
import math
from types import SimpleNamespace
import pytest
import torch
try:
    from . import small_sft_flashinfer_forward as candidate
except ImportError:
    import small_sft_flashinfer_forward as candidate


@pytest.mark.parametrize('shared',[True,False])
def test_strides_grouping_scale_and_natural_lse(monkeypatch,shared):
    q=torch.randn(1,65,8,512,dtype=torch.bfloat16)
    k,v=[torch.randn(1,65,1 if shared else 8,512,dtype=q.dtype).expand_as(q) for _ in range(2)]
    calls=[]
    def run(query,key,value,tmp,out,lse,*options):
        assert query.stride()==q.squeeze(0).stride() and query.data_ptr()==q.data_ptr()
        assert key.shape==(65,1 if shared else 8,512) and key.data_ptr()==k.data_ptr()
        assert value.shape==key.shape and value.data_ptr()==v.data_ptr()
        assert tmp.dtype==torch.uint8 and tmp.numel()==32*2**20
        assert options==(1,0,-1,None,None,None,None,0.,1.,1.,1e-4)
        out.copy_(query);lse.fill_(3.25);calls.append(True)
    monkeypatch.setattr(candidate,'_module',SimpleNamespace(run=run))
    y,lse,launch=candidate.forward(torch,q,k,v)
    assert calls==[True] and launch is None and torch.equal(y,q)
    assert lse.shape==(1,8,65) and lse.is_contiguous()
    torch.testing.assert_close(lse,torch.full_like(lse,3.25*math.log(2.)),rtol=0,atol=3e-7)
    assert q.shape==(1,65,8,512) and k.stride(2)==(0 if shared else 512)


def test_invalid_contract_fails_before_backend_and_allocation(monkeypatch):
    monkeypatch.setattr(candidate,'_module',SimpleNamespace(run=lambda *a:pytest.fail('backend called')))
    q=torch.empty(1,65,1,512,dtype=torch.bfloat16)
    with pytest.raises(ValueError,match='BSHD8'):candidate.forward(torch,q,q,q)


def test_uninitialized_backend_is_rejected(monkeypatch):
    monkeypatch.setattr(candidate,'_module',None)
    q=torch.empty(1,1,8,512,dtype=torch.bfloat16)
    with pytest.raises(RuntimeError,match='Initialize'):candidate.forward(torch,q,q,q)
