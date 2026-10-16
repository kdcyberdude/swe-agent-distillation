"""Compact storage must preserve every allowed pair and checkpoint replay."""
from types import SimpleNamespace
import pytest
import torch
from torch.utils.checkpoint import checkpoint
from benchmarks.training_perf.test_small_sft_util50_mlp import load


@pytest.mark.parametrize('tokens',[17,511,512,513,1025])
def test_csr_mask_exact_causal_window_and_replay(tokens):
    module=load('small_sft_util50_compact_mask.py')
    mask=module.create(torch,tokens,'cpu')
    rows=torch.arange(tokens)[:,None];cols=torch.arange(tokens)[None,:]
    expected=(cols<=rows)&(cols>rows-512)
    assert mask.dtype==torch.bool and torch.equal(mask.to_dense().squeeze(),expected)
    assert mask._nnz()==int(expected.sum())
    # The unchanged nonreentrant checkpoint may save/replay the sparse mask.
    x=torch.randn(1,3,requires_grad=True)
    y=checkpoint(lambda z,m:z.sin()+m.values().sum()*0,x,mask,use_reentrant=False)
    torch.testing.assert_close(torch.autograd.grad(y.sum(),x)[0],x.cos())


def test_mask_binding_restores_and_rejects_different_positions():
    module=load('small_sft_util50_compact_mask.py');original=lambda **kw:None
    gemma=SimpleNamespace(create_sliding_window_causal_mask=original)
    kwargs=dict(config=SimpleNamespace(sliding_window=512,_attn_implementation='sdpa'),
      inputs_embeds=torch.empty(1,17,1536),attention_mask=None,past_key_values=None,position_ids=torch.arange(17).unsqueeze(0))
    with module.binding(torch,gemma) as state:
        a=gemma.create_sliding_window_causal_mask(**kwargs);b=gemma.create_sliding_window_causal_mask(**kwargs)
        assert a is b and state['calls']==2 and state['bytes']<state['max_bytes']
        with pytest.raises(AssertionError):gemma.create_sliding_window_causal_mask(**dict(kwargs,position_ids=kwargs['position_ids']+1))
    assert gemma.create_sliding_window_causal_mask is original
