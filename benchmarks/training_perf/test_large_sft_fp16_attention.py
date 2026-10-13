"""CPU checks of represented FP16 operands and streamed attention arithmetic."""
import pytest
import torch
from benchmarks.training_perf import large_sft_fp16_attention as fp16


@pytest.mark.parametrize('scale',[2.**-80,1.,2.**80])
def test_power_of_two_scale_zero_and_range(scale):
    value=torch.tensor([0.,-.25,1.5])*scale
    half,shift=fp16.scaled_operand(torch,value)
    restored=torch.ldexp(half.float(),-shift)
    torch.testing.assert_close(restored,value,rtol=0,atol=0)
    assert 1<=float(half.abs().max())<2
    zero,zshift=fp16.scaled_operand(torch,torch.zeros(3))
    assert not zero.count_nonzero() and int(zshift)==0


def test_underflow_is_measured_rather_than_assumed_absent():
    value=torch.tensor([1.,2.**-30],dtype=torch.bfloat16)
    half,shift=fp16.scaled_operand(torch,value)
    restored=torch.ldexp(half.float(),-shift)
    assert restored[0]==value[0] and restored[1]==0


def test_scaled_product_returns_fp32_and_preserves_small_gradients():
    left=torch.tensor([[[1.,-1.],[.25,.75]]])*2.**-30
    right=torch.tensor([[[.5,.25],[.125,-.5]]],dtype=torch.bfloat16)
    actual=fp16.scaled_product(torch,left,right)
    assert actual.dtype==torch.float32
    torch.testing.assert_close(actual,left@right.float(),rtol=0,atol=0)


def test_seams_inverse_and_fp32_delta_preserved():
    changed=fp16.source();restored=changed
    for before,after in reversed(fp16.SEAMS):restored=restored.replace(after,before,1)
    assert restored==fp16.BASE.read_text()
    assert 'delta = (p * dp).sum(-1, keepdim=True)' in changed
    with pytest.raises(ValueError,match='admission'):fp16.create(None)


@pytest.mark.parametrize('window',[None,4])
def test_small_fp64_attention_vjp_and_protected_zero(window):
    torch.manual_seed(110)
    q=torch.randn(1,4,13,8).to(torch.bfloat16)
    k=torch.randn(1,2,13,8).to(torch.bfloat16)
    v=torch.randn_like(k)
    go=torch.randn(1,13,4,8).to(torch.bfloat16)
    namespace={'_scaled_product':fp16.scaled_product};exec(fp16.source(),namespace)
    # CPU emulates FP32 bmm output on the original represented BF16 inputs.
    class CPU:
        def __getattr__(self,name):return getattr(torch,name)
        def bmm(self,a,b,**kwargs):return torch.bmm(a.float(),b.float())
    actual=namespace['_compute'](CPU(),q,k,v,window,go)
    qq=q.double().requires_grad_();kk=k.double().requires_grad_();vv=v.double().requires_grad_()
    r=torch.arange(13);mask=r[None,:]>r[:,None]
    if window is not None:mask|=r[None,:]<r[:,None]-window+1
    p=(qq@kk.repeat_interleave(2,1).transpose(-1,-2)).masked_fill(mask,-torch.inf).softmax(-1)
    y=p@vv.repeat_interleave(2,1)
    expected=torch.autograd.grad(y,(qq,kk,vv),go.transpose(1,2).double())
    for a,e in zip(actual,expected):assert float((a.double()-e).norm()/e.norm())<.01
    assert not actual[0][:,:,0].count_nonzero()
    zeros=namespace['_compute'](CPU(),q,k,v,window,torch.zeros_like(go))
    assert all(not x.count_nonzero() for x in zeros)
