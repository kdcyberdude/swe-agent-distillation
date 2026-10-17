from contextlib import contextmanager
from types import MethodType,SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_token_stage as candidate


@pytest.mark.parametrize('fail',[False,True])
def test_shared_stage_binding_routes_by_owner_and_restores_on_failure(monkeypatch,fail):
    calls=[];scopes=[]
    @contextmanager
    def sibling_scope(*_args,**_kwargs):
        scopes.append('enter')
        try:yield
        finally:scopes.append('exit')
    monkeypatch.setattr(candidate.fast.local.qkv,'binding',sibling_scope)
    monkeypatch.setattr(candidate.fast.local.mlp,'binding',sibling_scope)
    def native_forward(inputs,spec):calls.append(spec['layer']);return inputs+spec['layer']
    native=SimpleNamespace(_native_forward=native_forward)
    def original_attention(self,inputs):return ALL_ATTENTION_FUNCTIONS.get_interface()(inputs)
    layers=[]
    for index in (0,2):
        attention=SimpleNamespace();attention.forward=MethodType(original_attention,attention)
        mlp=SimpleNamespace(_original_forward=lambda _module,x:x+10,forward=lambda x:x+20)
        layers.append(SimpleNamespace(index=index,module=SimpleNamespace(self_attn=attention,mlp=mlp),
            interface=lambda inputs,_index=index:inputs+_index,mode='replay' if index==0 else 'forward',
            fields={kind:torch.tensor([7.]) for kind in candidate.fast.local.KINDS.values()},
            saved_fields={},projection_reuses={kind:0 for kind in candidate.fast.local.KINDS.values()}))
    originals=[(layer.module.self_attn.forward,layer.module.mlp.forward) for layer in layers]
    def execute():
        with candidate.binding(torch,object(),native,layers):
            for layer in layers:
                assert layer.module.self_attn.forward(torch.tensor(3)).item()==3+layer.index
            assert native._native_forward(torch.tensor([1.]),dict(layer=0,stem='o_proj')).item()==7
            assert native._native_forward(torch.tensor([1.]),dict(layer=2,stem='gate_proj')).item()==3
            assert layers[0].module.mlp.forward(torch.tensor(1)).item()==11
            assert layers[1].module.mlp.forward(torch.tensor(1)).item()==21
            assert layers[0].projection_reuses['O']==1 and layers[1].saved_fields['gate'].item()==3
            assert calls==[2] and scopes==['enter','enter']
            if fail:raise RuntimeError('retained stage failure')
    if fail:
        with pytest.raises(RuntimeError,match='retained stage failure'):execute()
    else:execute()
    assert native._native_forward is native_forward and scopes==['enter','enter','exit','exit']
    assert all(layer.module.self_attn.forward is a and layer.module.mlp.forward is m
        for layer,(a,m) in zip(layers,originals))


def test_reverse_stage_propagates_input_gradient_before_next_layer():
    execution=object.__new__(candidate.Stage)
    p0,p1=object(),object();execution.rows=[(p0,),(p1,)]
    calls=[]
    def backward(index,scale,start,incoming,parameters):
        calls.append((index,start,incoming))
        return incoming*scale,incoming+index
    execution.layers=[SimpleNamespace(backward=lambda s,g,p:backward(0,2,s,g,p)),
        SimpleNamespace(backward=lambda s,g,p:backward(1,3,s,g,p))]
    assert execution.backward(31744,5,(p0,p1))==(30,15,6)
    assert calls==[(1,31744,5),(0,31744,15)]
