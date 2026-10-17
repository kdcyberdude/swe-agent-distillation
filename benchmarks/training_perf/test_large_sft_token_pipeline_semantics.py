import pytest
import torch

from benchmarks.training_perf import large_sft_token_pipeline_semantics as candidate


def weights():
    generator=torch.Generator().manual_seed(21)
    shapes=dict(q=(8,16),k=(8,8),v=(8,8),o=(16,8),qa=(8,32),qb=(32,16),
        va=(8,32),vb=(32,8),gate=(8,24),up=(8,24),down=(24,8))
    return [{key:(torch.randn(shape,generator=generator)*.1).bfloat16().double().requires_grad_(key in ('qa','qb','va','vb'))
        for key,shape in shapes.items()} for _ in range(2)]


def dense(inputs,layers):
    x=inputs;length=x.shape[1]
    mask=torch.ones(length,length,dtype=torch.bool).triu(1)
    for w in layers:
        q=(x@w['q']+(x@w['qa'])@w['qb']*2).reshape(1,length,4,4).transpose(1,2)
        k=(x@w['k']).reshape(1,length,2,4).transpose(1,2).repeat_interleave(2,dim=1)
        v=(x@w['v']+(x@w['va'])@w['vb']*2).reshape(1,length,2,4).transpose(1,2).repeat_interleave(2,dim=1)
        probability=(q@k.transpose(-1,-2)).masked_fill(mask,-float('inf')).softmax(-1)
        x=x+(probability@v).transpose(1,2).reshape(1,length,16)@w['o']
        x=x+((torch.nn.functional.gelu(x@w['gate'],approximate='tanh')*(x@w['up']))@w['down'])
    return x


@pytest.mark.parametrize('block',[8,16])
def test_full_causal_outputs_masked_global_loss_and_all_gradients(block):
    torch.manual_seed(5);layers=weights()
    inputs=[torch.randn(1,length,8).bfloat16().double().requires_grad_() for length in (37,42)]
    parameters=[x for w in layers for x in w.values() if x.requires_grad]
    logits_weight=torch.randn(8,13).bfloat16().double()
    expected=[dense(x,layers) for x in inputs]
    actual=[candidate.stream(torch,x,layers,block,heads=4,kv_heads=2,dim=4) for x in inputs]
    def loss(outputs):
        # Same total masked target count across both complete documents.
        return sum(-(x[:,-3:]@logits_weight).log_softmax(-1)[...,2].sum() for x in outputs)/6
    for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=1e-11,atol=1e-12)
    expected_grad=torch.autograd.grad(loss(expected),(*inputs,*parameters))
    actual_grad=torch.autograd.grad(loss(actual),(*inputs,*parameters))
    for a,b in zip(actual_grad,expected_grad):torch.testing.assert_close(a,b,rtol=1e-10,atol=1e-12)
    # Only last3 positions have loss. Prefix gradients must cross block K/V.
    assert all(float(g[:,0].abs().max())>1e-8 for g in actual_grad[:2])


def test_stream_state_is_fresh_for_each_complete_document():
    torch.manual_seed(6);layers=weights();x=torch.randn(1,19,8).bfloat16().double()
    first=candidate.stream(torch,x,layers,8,heads=4,kv_heads=2,dim=4)
    candidate.stream(torch,torch.zeros_like(x),layers,8,heads=4,kv_heads=2,dim=4)
    again=candidate.stream(torch,x,layers,8,heads=4,kv_heads=2,dim=4)
    assert torch.equal(first,again)


def test_manual_reverse_wave_consumes_future_KV_gradients_before_current_projection():
    torch.manual_seed(9);layers=weights()
    x=torch.randn(1,37,8).bfloat16().double().requires_grad_()
    expected=dense(x,layers);incoming=torch.zeros_like(expected)
    incoming[:,-3:]=torch.randn_like(incoming[:,-3:])/3
    parameters=[((i,name),weight) for i,w in enumerate(layers) for name,weight in w.items() if weight.requires_grad]
    gradients=torch.autograd.grad(expected,(x,*(w for _,w in parameters)),incoming)
    actual_input,actual_parameters=candidate.backward_stream(torch,x,layers,incoming,8,heads=4,kv_heads=2,dim=4)
    torch.testing.assert_close(actual_input,gradients[0],rtol=1e-10,atol=1e-12)
    for (key,_),reference in zip(parameters,gradients[1:]):
        torch.testing.assert_close(actual_parameters[key],reference,rtol=1e-10,atol=1e-12)
    assert float(actual_input[:,0].abs().max())>1e-8
