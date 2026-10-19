"""Actual owned factory composition and full-dP GEMM layout/precision contract."""
import ctypes as C
import inspect
from types import ModuleType, SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import small_sft_full_dp as candidate


@pytest.mark.parametrize('arch', (8,12))
@pytest.mark.parametrize('compressed', (False,True))
def test_factory_keeps_schedule_and_other_products(arch,compressed):
    from torch._library.custom_ops import OPDEF_TO_LIB
    class Arena:
        def get(self,*args,**kwargs):raise AssertionError('No construction allocation')
    proxy = ModuleType('CPU_full_dp_torch')
    proxy.__dict__.update(vars(torch))
    proxy.cuda = SimpleNamespace(get_device_capability=lambda:(arch,0))
    arena = Arena() if compressed else None
    registry = dict(OPDEF_TO_LIB)
    current = candidate.parent.build(proxy,column_output=False,arena=arena)
    changed = candidate.build(proxy,arena=arena)
    for result in (current,changed):
        assert inspect.getclosurevars(result.vjp).nonlocals['group_heads']==(4 if arch==8 else 1)
    assert changed.vjp.__globals__['_full_dp'] is candidate.full_dp
    assert '_full_dp(torch,dp,g[:,start:end],v[:,:end])' in changed.source
    for product in ['torch.bmm(ds,k[:,:end])', '_accumulate(torch,dk[:,:end],ds,q[:,start:end])',
                    '_accumulate(torch,dv[:,:end],p,g[:,start:end])']:
        assert product in changed.source and product in current.source
    assert 'range(0,length,2048)' in changed.source
    assert 'min(start+2048,length)' in changed.source
    assert changed.vjp.__globals__['_accumulate'].__code__.co_code==current.vjp.__globals__['_accumulate'].__code__.co_code
    kernel = changed.vjp.__globals__['SOURCE']
    assert 'dp=tl.dot' not in kernel and 'dp=tl.load(DP+offset' in kernel
    assert 'active=active | (tl.sum((g!=0).to(tl.int32),1)>0)' in kernel
    assert 'score=tl.dot(q,k,score)' in kernel and 'ds=p*(dp-delta[:,None])' in kernel
    assert changed.proof['compressible_memory']==compressed
    assert OPDEF_TO_LIB.keys()==registry.keys() and all(OPDEF_TO_LIB[k] is v for k,v in registry.items())
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('shared_value', (False,True))
def test_cublas_abi_full_product_and_strides(monkeypatch,shared_value):
    heads,rows,keys = 4,33,65
    g = torch.randn(1,rows+2,8,512).bfloat16().transpose(1,2).squeeze(0)[:heads,1:rows+1]
    v = torch.randn(1 if shared_value else heads,keys+3,512).bfloat16()[:,:keys]
    if shared_value:v = v.expand(heads,-1,-1)
    output = torch.empty((heads,rows,keys),dtype=torch.float32)
    calls = []
    def gemm(*args):
        calls.append(args)
        assert args[:6]==(123,1,0,keys,rows,512)
        assert C.cast(args[6],C.POINTER(C.c_float)).contents.value==1.
        assert args[7:11]==(v.data_ptr(),14,v.stride(1),v.stride(0))
        assert args[11:15]==(g.data_ptr(),14,g.stride(1),g.stride(0))
        assert C.cast(args[15],C.POINTER(C.c_float)).contents.value==0.
        assert args[16:]==(output.data_ptr(),0,keys,rows*keys,heads,68,99)
        return 0
    monkeypatch.setattr(candidate,'_cublas',lambda _:SimpleNamespace(cublasGemmStridedBatchedEx=gemm))
    proxy = SimpleNamespace(bfloat16=torch.bfloat16,float32=torch.float32,
                            cuda=SimpleNamespace(current_blas_handle=lambda:123))
    candidate.full_dp(proxy,output,g,v)
    assert len(calls)==1
    # All rows, including represented zero rows, are submitted to one full GEMM.
    g.zero_();candidate.full_dp(proxy,output,g,v)
    assert len(calls)==2 and calls[0][3:6]==calls[1][3:6]


def test_isolated_scope_rejects_registration():
    with pytest.raises(ValueError,match='isolated'):
        candidate.build(None,register=True)


def test_source_pin_rejects_modified_kernel():
    with pytest.raises(AssertionError):
        candidate.rewrite_kernel('different source')
