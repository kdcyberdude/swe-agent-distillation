"""Small CPU autograd proof of all-query/all-head streamed sample oracle."""
import pytest
import torch
from benchmarks.training_perf.large_sft_long_oracle_probe import selected_reference


@pytest.mark.parametrize('window',[None,4])
@pytest.mark.parametrize('sparse',[False,True])
def test_streamed_reference_matches_full_autograd_with_partial_chunk(window,sparse):
    torch.manual_seed(710)
    heads,total,dim=2,13,5
    q=torch.randn(heads,total,dim,dtype=torch.float64,requires_grad=True)
    k=torch.randn(total,dim,dtype=torch.float64,requires_grad=True)
    v=torch.randn(total,dim,dtype=torch.float64,requires_grad=True)
    go=torch.randn(total,heads,dim,dtype=torch.float64)
    if sparse:go[:-3]=0
    rows=torch.arange(total)
    mask=rows[None,:]>rows[:,None]
    if window is not None:mask|=rows[None,:]<rows[:,None]-window+1
    p=(q@k.T).masked_fill(mask,-torch.inf).softmax(-1)
    y=p@v
    gradients=torch.autograd.grad(y,(q,k,v),go.transpose(0,1))
    positions=[0,1,3,4,6,11,12]
    expected={'Y':y[:,positions],'gQ':gradients[0][:,positions],
              'gK':gradients[1][None,positions],'gV':gradients[2][None,positions]}
    actual=selected_reference(torch,q.detach(),k.detach(),v.detach(),go,positions,window,chunk=5,sparse=sparse)
    for name in expected:
        torch.testing.assert_close(actual[name],expected[name],rtol=1e-12,atol=1e-12)
