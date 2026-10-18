"""CPU branch/alias/checkpoint proofs; these do not qualify CUDA arithmetic."""
import pytest
import torch
from torch.utils.checkpoint import checkpoint

import small_sft_residual_rms as candidate


class Kernel:
    def __init__(self,function):self.function = function
    def __getitem__(self,grid):return self.function


@pytest.fixture
def operation(monkeypatch):
    def forward(x,w,y,s,r,skip,post,h,t,d,*args,**kwargs):
        assert kwargs['enable_fp_fusion'] is False
        xx = x.float()
        ss = xx.square().mean(-1,keepdim=True)+1e-6
        rr = ss.pow(-.5)
        rounded = (xx*rr*w.float()).to(torch.bfloat16).reshape(y.shape)
        if post:rounded = rounded+skip
        y.copy_(rounded);s.copy_(ss.reshape(-1));r.copy_(rr.reshape(-1))
    def backward(g,x,w,s,r,dx,skip,has_skip,*args,**kwargs):
        assert kwargs['enable_fp_fusion'] is False
        xx = x.float();gg = g.float()*w.float()
        ds = (gg*xx).sum(-1,keepdim=True)*(-.5)*s.reshape(x.shape[:-1]+(1,)).pow(-1.5)
        rounded = (gg*r.reshape(x.shape[:-1]+(1,))+(ds/x.shape[-1]*2)*xx).to(torch.bfloat16)
        if has_skip:rounded = rounded+skip
        dx.copy_(rounded.reshape(dx.shape))
    monkeypatch.setattr(candidate,'kernels',lambda:(Kernel(forward),Kernel(backward)))
    fn = candidate.create(torch,enabled=True)
    closure = dict(zip(fn.__code__.co_freevars,(c.cell_contents for c in fn.__closure__)))
    return closure['ResidualRMS'].apply


def native(x,w):
    values = x.float()
    return (values*(values.square().mean(-1,keepdim=True)+1e-6).pow(-.5)*w.float()).to(x.dtype)


@pytest.mark.parametrize('post,branches',[(True,'both'),(False,'both'),(False,'normalized_only'),(False,'skip_only')])
@pytest.mark.parametrize('checkpointed',[False,True])
def test_native_branches_alias_and_checkpoint(operation,post,checkpointed,branches):
    torch.manual_seed(734)
    values = torch.randn(1,7,1536,dtype=torch.bfloat16)
    weight = torch.randn(1536,dtype=torch.bfloat16)
    g = torch.randn_like(values);sg = torch.randn(1,1536,7,dtype=torch.bfloat16).transpose(1,2)
    results = []
    for fused in (False,True):
        x = values.clone().requires_grad_();skip = values.flip(-1).requires_grad_()
        def compute(a,b):
            if fused:return operation(a,weight,b if post else None,post)
            y = native(a,weight)
            return b+y if post else (y,a)
        result = checkpoint(compute,x,skip,use_reentrant=False) if checkpointed else compute(x,skip)
        if post:
            y = result;torch.autograd.backward(y,g)
        else:
            y,identity = result
            assert identity.data_ptr()==x.data_ptr() and torch.equal(identity,x)
            outputs,gradients = [],[]
            if branches!='skip_only':outputs.append(y);gradients.append(g)
            if branches!='normalized_only':outputs.append(identity);gradients.append(sg)
            torch.autograd.backward(outputs,gradients)
        results.append((y.detach(),x.grad,skip.grad))
    torch.testing.assert_close(results[0][0],results[1][0],rtol=0,atol=0)
    for a,b in zip(results[0][1:],results[1][1:]):
        if a is None:assert b is None
        else:torch.testing.assert_close(a,b,rtol=.01,atol=.001)
    assert weight.grad is None


def test_exact_source_edits_and_original_rounding():
    source = candidate.source()
    assert source.count('dx.to(tl.bfloat16,fp_downcast_rounding="rtne")')==1
    assert source.count('y.to(tl.bfloat16,fp_downcast_rounding="rtne")')==1
    assert source.count('rounded.to(tl.float32)+skip')==2


def test_explicit_component_and_shape_admission():
    with pytest.raises(ValueError,match='Explicit'):candidate.create(torch)
    fn = candidate.create(torch,enabled=True)
    with pytest.raises(ValueError,match='D1536'):fn(torch.ones(1,7,1536,dtype=torch.bfloat16),torch.ones(1536,dtype=torch.bfloat16))
