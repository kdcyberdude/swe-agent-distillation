"""Paired products preserve output layout and weighted input VJPs."""
import pytest
import torch

from small_sft62_pair_products import pair


@pytest.mark.parametrize('rows',[1,7,31])
def test_outputs_and_weighted_input_vjp_preserve_both_branches(rows):
    generator = torch.Generator().manual_seed(961)
    weights = torch.randn(2,11,5,generator=generator,dtype=torch.float64)
    x = torch.randn(1,rows,5,generator=generator,dtype=torch.float64).requires_grad_()
    gradients = [torch.randn(1,rows,11,generator=generator,dtype=torch.float64)/2027 for _ in range(2)]
    actual = pair(torch,x,weights)
    original = tuple(torch.nn.functional.linear(x,w) for w in weights)
    for a,b in zip(actual,original):
        torch.testing.assert_close(a,b,rtol=1e-13,atol=1e-13)
        assert a.is_contiguous()
    assert actual[0].untyped_storage().data_ptr()==actual[1].untyped_storage().data_ptr()
    assert actual[0].data_ptr()+actual[0].numel()*actual[0].element_size()<=actual[1].data_ptr()
    dx = torch.autograd.grad(actual,x,gradients)[0]
    expected = torch.autograd.grad(original,x,gradients)[0]
    torch.testing.assert_close(dx,expected,rtol=1e-13,atol=1e-13)
