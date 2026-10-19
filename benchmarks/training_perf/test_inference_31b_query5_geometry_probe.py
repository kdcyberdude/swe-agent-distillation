import pytest
import torch

from inference_31b_query5_geometry_probe import represented_proxy


def test_same_represented_groups_and_masked_page_tail():
    q = torch.arange(33*4096).reshape(33,4096).to(torch.bfloat16)
    k = torch.arange(33*512).reshape(33,512).to(torch.bfloat16)
    query,key,value = represented_proxy(q,k,k,33,5)
    assert query.shape == (5,32,512) and key.shape == value.shape == (2,32,4,512)
    for group in range(4):
        assert torch.equal(query[:,8*group:8*(group+1)],q[-5:].reshape(5,8,512))
        assert torch.equal(key[:,:,group].reshape(64,512)[:33],k)
        assert torch.isnan(key[:,:,group].reshape(64,512)[33:]).all()


@pytest.mark.parametrize('length,count',[(5,6),(34,5),(2,5)])
def test_reject_nonrepresented_rows(length,count):
    with pytest.raises(ValueError,match='represented causal rows'):
        represented_proxy(torch.zeros(33,4096),torch.zeros(33,512),torch.zeros(33,512),length,count)
