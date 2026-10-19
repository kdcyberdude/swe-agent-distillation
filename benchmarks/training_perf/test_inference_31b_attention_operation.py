import math

import pytest
import torch

from inference_31b_attention_operation import reference_selected,serving_pages


def test_native_interleaved_KV_view_preserves_every_BF16_word_and_masked_tail():
    key = torch.arange(33*2048).reshape(33,2048).to(torch.bfloat16)
    value = -key
    k,v = serving_pages(key,value)
    assert k.shape == v.shape == (2,32,4,512)
    assert k.stride() == v.stride() == (131072,1024,32768,1)
    assert torch.equal(k.reshape(64,2048)[:33],key) and torch.equal(v.reshape(64,2048)[:33],value)
    assert torch.isnan(k[1,1:]).all() and torch.isnan(v[1,1:]).all()


def test_selected_GQA_reference_matches_independent_scalar_softcapped_causal_sum():
    query = torch.tensor([[1.,-2.,3.,.5],[-1.,2.,.25,-.5]],dtype=torch.bfloat16)
    key = torch.tensor([[1.,2.],[.5,-1.],[2.,3.],[-1.,4.]],dtype=torch.bfloat16)
    value = torch.tensor([[2.,1.],[-1.,3.],[4.,-2.],[7.,1.]],dtype=torch.bfloat16)
    meta = dict(num_heads=2,num_kv_heads=1,head_size=2,scale=.7,logits_soft_cap=2.,sliding_window=[-1,-1])
    actual = reference_selected(query,key,value,[1,3],meta)
    expected = []
    for q,position in zip(query.tolist(),[1,3],strict=True):
        outputs = []
        for head in range(2):
            scores = [2*math.tanh(.7*math.fsum(q[2*head+i]*float(k[i]) for i in range(2))/2) for k in key[:position+1]]
            weights = [math.exp(s-max(scores)) for s in scores]
            outputs.extend(math.fsum(w*float(v[i]) for w,v in zip(weights,value[:position+1],strict=True))/math.fsum(weights) for i in range(2))
        expected.append(outputs)
    torch.testing.assert_close(actual,torch.tensor(expected,dtype=torch.float64),rtol=1e-14,atol=1e-14)


@pytest.mark.parametrize('kind',['precision','position','finite'])
def test_invalid_reference_inputs_rejected(kind):
    q = torch.ones(1,4,dtype=torch.bfloat16); k = torch.ones(2,2,dtype=torch.bfloat16)
    positions = [2] if kind == 'position' else [1]
    if kind == 'precision': q = q.float()
    if kind == 'finite': k[0,0] = float('nan')
    meta = dict(num_heads=2,num_kv_heads=1,head_size=2,scale=1.,logits_soft_cap=0.,sliding_window=[-1,-1])
    with pytest.raises(ValueError): reference_selected(q,k,k,positions,meta)
