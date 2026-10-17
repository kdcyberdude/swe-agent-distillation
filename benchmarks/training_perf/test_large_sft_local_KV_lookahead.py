from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_local_KV_lookahead as candidate
from benchmarks.training_perf import large_sft_token_values as values


@pytest.mark.parametrize('verify',[False,True])
def test_native_base_capture_and_reuse_skips_exactly_the_selected_native_calls(monkeypatch,verify):
    monkeypatch.setattr(candidate.parent.LocalLayer,'binding',lambda self:nullcontext())
    layer=object.__new__(candidate.Layer);layer.index=0;layer.torch=torch;layer.mode='forward'
    layer.preparing=True;layer.prepared_base={};layer.current_base=None;layer.verify_native_base=verify
    layer.base_captures=layer.base_hits=layer.base_checks=layer.fresh_base_outputs=0
    calls=[];weight=torch.arange(12,dtype=torch.bfloat16).reshape(3,4)/4
    def native(inputs,spec):calls.append(spec['stem']);return inputs@weight
    layer.native=SimpleNamespace(_native_forward=native)
    inputs=torch.arange(6,dtype=torch.bfloat16).reshape(1,2,3)
    specs=[dict(layer=0,stem='model.layers.0.'+kind,shape=(4,3)) for kind in candidate.BASES]
    with layer.binding():
        for spec in specs:layer.native._native_forward(inputs,spec)
        layer.current_base=dict(start=1024,values=layer.prepared_base)
        layer.preparing=False;layer.mode='replay';layer.start=1024
        for spec in specs:assert torch.equal(layer.native._native_forward(inputs.clone(),spec),inputs@weight)
    assert len(calls)==(6 if verify else 3) and layer.base_captures==layer.base_hits==3
    assert layer.base_checks==(3 if verify else 0) and not layer.current_base['values']
    assert layer.native._native_forward is native


@pytest.mark.parametrize('failure',['mutation','descriptor','geometry'])
def test_cached_QKV_certificate_rejects_changed_state_and_restores_binding(monkeypatch,failure):
    monkeypatch.setattr(candidate.parent.LocalLayer,'binding',lambda self:nullcontext())
    layer=object.__new__(candidate.Layer);layer.index=0;layer.torch=torch;layer.mode='forward'
    layer.preparing=True;layer.prepared_base={};layer.current_base=None;layer.verify_native_base=False
    layer.base_captures=layer.base_hits=layer.base_checks=layer.fresh_base_outputs=0
    def native(inputs,spec):return inputs.clone()
    layer.native=SimpleNamespace(_native_forward=native)
    inputs=torch.ones((1,2,3),dtype=torch.bfloat16);spec=dict(layer=0,stem='q_proj',shape=(3,3))
    with pytest.raises(AssertionError):
        with layer.binding():
            layer.native._native_forward(inputs,spec)
            layer.preparing=False;layer.mode='replay';layer.start=1024
            layer.current_base=dict(start=1024,values=layer.prepared_base)
            if failure=='mutation':layer.prepared_base['q_proj']['value'].zero_()
            elif failure=='descriptor':spec['shape']=(4,3)
            else:inputs=inputs.float()
            layer.native._native_forward(inputs,spec)
    assert layer.native._native_forward is native


@pytest.mark.parametrize('GPU_MLP',[False,True])
def test_previous_root_field_slice_handles_host_layout_and_short_tail(GPU_MLP):
    fields=values.ROOT if GPU_MLP else values.FIELDS
    width=sum(n for _,n in fields);host=torch.zeros(2050*width,dtype=torch.bfloat16)
    for start,length in ((0,1024),(1024,1024),(2048,2)):
        record={name:torch.full((1,length,n),start+index,dtype=torch.bfloat16)
            for index,(name,n) in enumerate(fields)}
        host[start*width:(start+length)*width].copy_(values.pack(torch,record,fields,length))
        actual=host.narrow(0,start*width,length*5376).view(1,length,5376)
        assert torch.equal(actual,record['root'])
