from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_efficient_attention as candidate


@pytest.mark.parametrize('window', [None, 4])
def test_operator_layout_mask_and_gqa_gradients_match_dense_reference(window):
    torch.manual_seed(7)
    q = torch.randn(1, 8, 13, 8).bfloat16()
    k, v = [torch.randn(1, 2, 13, 8).bfloat16() for _ in range(2)]
    incoming = torch.randn(1, 13, 8, 8).bfloat16()
    def forward(query, key, value, *args, scale, window_size):
        assert args == (None, None, None, None, None, 0.0, 1, args[-1])
        assert query.dtype == key.dtype == value.dtype == torch.float32
        rows = torch.arange(query.shape[1])
        mask = rows[None, :] <= rows[:, None]
        if window_size is not None:
            mask &= rows[None, :] > rows[:, None] - window_size
        scores = torch.einsum('bqhd,bkhd->bhqk', query, key) * scale
        output = torch.einsum('bhqk,bkhd->bqhd', scores.masked_fill(~mask, -torch.inf).softmax(-1), value)
        return output, None, None, None, query.shape[1], key.shape[1]
    def backward(go, query, key, value, *args, scale, num_splits_key, window_size):
        assert num_splits_key == 1
        with torch.enable_grad():
            operands = [x.detach().requires_grad_() for x in (query,key,value)]
            output = forward(*operands, None,None,None,None,None,0.0,1,True,
                             scale=scale, window_size=window_size)[0]
            grads = torch.autograd.grad(output, operands, go)
        return *grads, None
    fake = SimpleNamespace(**{**vars(torch), 'ops':SimpleNamespace(aten=SimpleNamespace(
        _efficient_attention_forward=forward, _efficient_attention_backward=backward))})
    actual = candidate.compute(fake, q,k,v,window)
    gradients = candidate.compute(fake, q,k,v,window,incoming)
    inputs = [x.float().requires_grad_() for x in (q,k,v)]
    query, key, value = inputs
    key = key.repeat_interleave(4,1); value = value.repeat_interleave(4,1)
    expected = forward(query.transpose(1,2),key.transpose(1,2),value.transpose(1,2),
        None,None,None,None,None,0.0,1,False,scale=1.0,window_size=window)[0]
    reference = torch.autograd.grad(expected, inputs, incoming.float())
    torch.testing.assert_close(actual, expected.bfloat16(), atol=0, rtol=0)
    for a,b in zip(gradients, reference):
        torch.testing.assert_close(a,b.bfloat16(),atol=0,rtol=0)


def test_head_partitions_cover_each_query_and_its_original_kv_head():
    for kv in (4,16):
        parts = list(candidate.head_parts(32,kv))
        assert [h for _,a,b in parts for h in range(a,b)] == list(range(32))
        assert all(h == a//(32//kv) == (b-1)//(32//kv) for h,a,b in parts)
