import pytest
import torch

from benchmarks.training_perf import large_sft_flex_attention as candidate


@pytest.mark.parametrize('window', [None, 3, 1024])
def test_masks_include_self_and_exact_window_boundary(window):
    rows = torch.arange(13)
    expected = rows[:,None] >= rows[None,:]
    if window is not None:
        expected &= rows[:,None]-rows[None,:] < window
    actual = candidate.mask_for(window)(0,0,rows[:,None],rows[None,:])
    assert torch.equal(actual,expected) and actual.diag().all()


def test_vjp_adapter_preserves_gqa_and_incoming_layout():
    torch.manual_seed(7)
    q = torch.randn(1,4,13,16,dtype=torch.float64)
    k,v = (torch.randn(1,2,13,16,dtype=torch.float64) for _ in range(2))
    incoming = torch.randn(1,13,4,16,dtype=torch.float64)
    engine = object.__new__(candidate.Engine)
    engine.torch = torch
    def expression(query,key,value,window):
        key,value = (x.repeat_interleave(2,1) for x in (key,value))
        mask = torch.ones(13,13,dtype=torch.bool).tril()
        scores = (query@key.transpose(-1,-2)).masked_fill(~mask,-torch.inf)
        return scores.softmax(-1)@value
    engine.output = expression
    expected_inputs = [x.detach().requires_grad_() for x in (q,k,v)]
    expected = torch.autograd.grad(expression(*expected_inputs,None),expected_inputs,incoming.transpose(1,2))
    with torch.no_grad():
        actual = engine.vjp(q,k,v,incoming,None)
        zeros = engine.vjp(q,k,v,torch.zeros_like(incoming),None)
    for observed,reference in zip(actual,expected):
        torch.testing.assert_close(observed,reference,rtol=0,atol=0)
    assert all(not bool(g.count_nonzero()) for g in zeros)
    assert all(x.grad is None and not x.requires_grad for x in (q,k,v))
