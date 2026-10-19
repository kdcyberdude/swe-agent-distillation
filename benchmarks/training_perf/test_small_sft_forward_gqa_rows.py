"""Grouped-query addressing preserves causal rows, outputs and weighted VJPs."""
import pytest
import torch

from benchmarks.training_perf import small_sft_forward_gqa_rows as candidate


def test_exact_address_only_source_inverse():
    text = candidate.source()
    assert text.count('tl.dot(') == 2 and 'out_dtype=tl.float16' not in text
    for before, after in reversed(candidate.EDITS):
        text = text.replace(after,before,1)
    assert text == candidate.native().SOURCE


@pytest.mark.parametrize('length', (17,65))
def test_ragged_head_token_mapping_and_weighted_gradients(length):
    torch.manual_seed(length)
    q = (torch.randn(1,length,8,512,dtype=torch.float64)*.1).requires_grad_()
    k = (torch.randn(1,length,1,512,dtype=torch.float64)*.1).requires_grad_()
    v = torch.randn_like(k).requires_grad_()
    incoming = torch.randn_like(q)/7
    mask = torch.arange(length)[None,:] <= torch.arange(length)[:,None]
    score = q.transpose(1,2)@k.transpose(1,2).transpose(2,3)
    expected = (score.masked_fill(~mask,-torch.inf).softmax(-1)@v.transpose(1,2)).transpose(1,2)
    expected_grad = torch.autograd.grad(expected,(q,k,v),incoming,retain_graph=True)
    linear = torch.arange(length*8)
    positions, heads = linear//8, linear%8
    flat = q.reshape(1,length*8,512)
    grouped_score = flat@k[:,:,0].transpose(1,2)
    grouped_mask = torch.arange(length)[None,:] <= positions[:,None]
    actual = (grouped_score.masked_fill(~grouped_mask,-torch.inf).softmax(-1)@v[:,:,0]).reshape_as(q)
    actual_grad = torch.autograd.grad(actual,(q,k,v),incoming)
    torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
    for a,b in zip(actual_grad,expected_grad):
        torch.testing.assert_close(a,b,rtol=1e-12,atol=1e-12)
    # Each output/LSE address is owned exactly once, including a partial tile.
    assert torch.equal(torch.bincount(heads*length+positions),torch.ones(length*8,dtype=torch.int64))
    block = linear//64
    grouped_iterations = torch.minimum(torch.full_like(block,length),(block+1)*8).add(63)//64
    original_iterations = torch.minimum(torch.full_like(positions,length),(positions//64+1)*64).add(63)//64
    assert torch.equal(grouped_iterations,original_iterations)
