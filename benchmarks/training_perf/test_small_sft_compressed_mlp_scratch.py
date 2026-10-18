"""CPU checks for full-product coverage, dirty-buffer reuse and output ownership."""
from types import SimpleNamespace
import pytest
import torch
try:
    from . import small_sft_compressed_mlp_scratch as candidate
    from .small_sft_zero_reconstruction import input_vjp as original
except ImportError:
    import small_sft_compressed_mlp_scratch as candidate
    from small_sft_zero_reconstruction import input_vjp as original


class Arena:
    def __init__(self):self.tensors = {}
    def get(self,torch,key,shape,dtype):
        if key not in self.tensors:self.tensors[key] = torch.full(shape,float('nan'),dtype=dtype)
        assert self.tensors[key].shape==shape
        return self.tensors[key]


class Gate:
    def __getitem__(self,grid):
        def run(g,u,dm,y,dg,du,*args,**kwargs):
            old_g,old_u = g.clone(),u.clone()
            dg.copy_(dm*old_u);du.copy_(dm*old_g)
        return run


@pytest.mark.parametrize('active',[False,True])
def test_full_dense_products_ragged_reuse_and_independent_output(monkeypatch,active):
    torch.manual_seed(7)
    x = torch.randn(1,7,16,dtype=torch.bfloat16)
    incoming = torch.zeros_like(x)
    if active:incoming[:,-1] = 1
    weights = (torch.randn(32,16,dtype=x.dtype),torch.randn(32,16,dtype=x.dtype),torch.randn(16,32,dtype=x.dtype))
    fast = SimpleNamespace(product=lambda t,a,w:t.nn.functional.linear(a,w),gate=SimpleNamespace(_kernel=Gate()))
    fast.input_vjp = lambda *args:(_ for _ in ()).throw(AssertionError('Unexpected dense replay'))
    expected = original(torch,fast,x,incoming,weights)
    arena = Arena();calls = [];mm = candidate.product
    def observed(t,value,weight,out):
        calls.append((tuple(value.shape),tuple(weight.shape)))
        return mm(t,value,weight,out)
    monkeypatch.setattr(candidate,'product',observed)
    with torch.no_grad():actual = candidate.input_vjp(torch,fast,x,incoming,weights,arena=arena,capacity=9)
    assert torch.equal(actual,expected)
    assert calls==[((1,7,16),(32,16)),((1,7,32),(16,32)),((1,7,32),(16,32))]
    assert len(arena.tensors)==5 and all(actual.data_ptr()!=t.data_ptr() for t in arena.tensors.values())
    saved = actual.clone();pointers = {k:t.data_ptr() for k,t in arena.tensors.items()}
    with torch.no_grad():candidate.input_vjp(torch,fast,x[:,:3],torch.zeros_like(x[:,:3]),weights,arena=arena,capacity=9)
    assert torch.equal(actual,saved) and pointers=={k:t.data_ptr() for k,t in arena.tensors.items()}


def test_dense_incoming_preserves_original_fallback():
    x = torch.ones(1,3,16,dtype=torch.bfloat16);token = object()
    fast = SimpleNamespace(input_vjp=lambda *args:token)
    arena = Arena()
    assert candidate.input_vjp(torch,fast,x,x,(None,None,None),arena=arena,capacity=3) is token
    assert not arena.tensors


def test_capacity_rejected_before_scratch_mutation():
    x = torch.zeros(1,4,16,dtype=torch.bfloat16);arena = Arena()
    with pytest.raises(ValueError,match='Bounded'):
        candidate.input_vjp(torch,None,x,x,(None,None,None),arena=arena,capacity=3)
    assert not arena.tensors
