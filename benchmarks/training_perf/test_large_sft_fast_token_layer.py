import ast
from contextlib import nullcontext
from types import MethodType,SimpleNamespace

import torch
import pytest

from benchmarks.training_perf import large_sft_fast_token_layer as candidate


@pytest.mark.parametrize('global_attention',[False,True])
def test_replay_placeholder_keeps_attention_VJP_for_strided_natural_tail(global_attention):
    source=ast.parse(candidate.constructor_source(global_attention))
    stream=next(node for node in source.body[0].body if isinstance(node,ast.ClassDef) and node.name=='Stream')
    q=torch.arange(30,dtype=torch.float32).reshape(1,2,5,3).requires_grad_()
    k=torch.zeros((1,1,5,3),requires_grad=True);v=torch.zeros_like(k,requires_grad=True)
    def unexpected(*_args,**_kwargs):raise AssertionError('Attention forward ran during replay')
    def backward(saved,incoming,start):
        assert saved is q and start==31744
        return incoming.transpose(1,2)*2,incoming.sum(2).unsqueeze(1)*3,incoming.sum(2).unsqueeze(1)*4
    layer=SimpleNamespace(mode='replay',start=31744,skipped_attention_replays=0,
        frame=SimpleNamespace(forward_operation=unexpected,backward=backward))
    namespace=dict(torch=torch,layer=layer)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[stream],type_ignores=[])),'actual Stream','exec'),namespace)
    result=namespace['Stream'].apply(q,k,v)
    incoming=torch.arange(result.numel(),dtype=torch.float32).reshape(result.shape)
    gradients=torch.autograd.grad(result,(q,k,v),incoming)
    assert result.shape==(1,5,2,3) and result.is_contiguous() and not result.count_nonzero()
    assert torch.equal(gradients[0],incoming.transpose(1,2)*2)
    assert torch.equal(gradients[1],incoming.sum(2).unsqueeze(1)*3)
    assert torch.equal(gradients[2],incoming.sum(2).unsqueeze(1)*4)
    assert layer.skipped_attention_replays==1


def test_cached_projections_keep_frozen_weight_VJPs_without_native_forward(monkeypatch):
    execution=object.__new__(candidate.LocalLayer)
    attention=SimpleNamespace()
    attention.forward=MethodType(lambda self,inputs:inputs,attention)
    mlp=SimpleNamespace(_original_forward=lambda _module,inputs:inputs,forward=lambda inputs:inputs)
    execution.module=SimpleNamespace(self_attn=attention,mlp=mlp)
    execution.policy=object();execution.index=0;execution.mode='replay';execution.start=31744
    execution.torch=torch;execution.projection_reuses={kind:0 for kind in candidate.local.KINDS.values()}
    weight=torch.arange(12,dtype=torch.float32).reshape(3,4)/4
    inputs=torch.arange(15,dtype=torch.float32).reshape(1,5,3).requires_grad_()
    expected=inputs.detach()@weight
    execution.fields={kind:expected for kind in candidate.local.KINDS.values()}
    def unexpected(*_args,**_kwargs):raise AssertionError('Native projection replay ran')
    execution.native=SimpleNamespace(_native_forward=unexpected)
    namespace=candidate.LocalLayer.binding.__wrapped__.__globals__
    monkeypatch.setitem(namespace,'qkv',SimpleNamespace(binding=lambda *_args,**_kwargs:nullcontext()))
    monkeypatch.setitem(namespace,'mlp',SimpleNamespace(binding=lambda *_args,**_kwargs:nullcontext()))
    class OriginalFrozen(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x,stem):
            return execution.native._native_forward(x,dict(stem=stem,layer=0))
        @staticmethod
        def backward(ctx,incoming):return incoming@weight.T,None
    original_attention=attention.forward;original_mlp=mlp.forward
    with execution.binding():
        for stem in candidate.local.KINDS:
            output=OriginalFrozen.apply(inputs,'model.layers.0.'+stem)
            assert torch.equal(output,expected)
            assert torch.equal(torch.autograd.grad(output.sum(),inputs)[0],torch.ones_like(expected)@weight.T)
    assert execution.native._native_forward is unexpected
    assert attention.forward is original_attention and mlp.forward is original_mlp
    assert all(count==1 for count in execution.projection_reuses.values())
