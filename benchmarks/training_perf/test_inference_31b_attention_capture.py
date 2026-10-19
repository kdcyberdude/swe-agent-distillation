from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from inference_31b_attention_capture import export,install


class Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.impl = SimpleNamespace(num_heads=32,num_kv_heads=4,head_size=512,
            sliding_window=(-1,-1),scale=1.,logits_soft_cap=0.)

    def forward(self,q,k,v): return q


class Model(torch.nn.Module):
    def __init__(self): super().__init__(); self.attention = Attention()

    def named_modules(self):
        yield '',self
        yield 'model.layers.5.self_attn.attn',self.attention


def test_actual_hooks_preserve_objects_and_retain_exact_rows_and_all_KV(tmp_path):
    model = Model(); rows = [0,1023,1024,8192]
    install(model,8193,rows)
    for start in range(0,8193,1024):
        count = min(1024,8193-start)
        q = torch.full((count,16384),float(start),dtype=torch.bfloat16)
        k = torch.full((count,2048),float(start),dtype=torch.bfloat16)
        assert model.attention(q,k,k) is q
        q.zero_(); k.zero_()
    result = export(model,tmp_path/'capture')
    saved = load_file(tmp_path/'capture/global_attention.safetensors')
    assert saved['k'].shape == saved['v'].shape == (8193,2048)
    assert torch.equal(saved['rows'],torch.tensor(rows))
    assert saved['q'][:,0].tolist() == [0,0,1024,8192]
    assert torch.equal(saved['q'],saved['output'])
    assert not model.attention._forward_pre_hooks and not model.attention._forward_hooks
    assert not hasattr(model,'_global_capture') and result['tokens'] == 8193


def test_incomplete_capture_cannot_be_exported(tmp_path):
    model = Model(); install(model,8193,[8192])
    with pytest.raises(ValueError,match='Incomplete'):
        export(model,tmp_path/'capture')
    assert not (tmp_path/'capture').exists()


@pytest.mark.parametrize('kind',['precision','padded_chunk','geometry'])
def test_bad_capture_does_not_advance_offset(kind):
    model = Model(); install(model,8193,[8192])
    count = 1025 if kind == 'padded_chunk' else 2
    width = 16383 if kind == 'geometry' else 16384
    dtype = torch.float32 if kind == 'precision' else torch.bfloat16
    with pytest.raises(ValueError):
        model.attention(torch.ones(count,width,dtype=dtype),
            torch.ones(count,2048,dtype=dtype),torch.ones(count,2048,dtype=dtype))
    assert model._global_capture['offset'] == 0
