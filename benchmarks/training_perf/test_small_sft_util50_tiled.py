"""Ragged rows across measured BF16 chunk sizes retain exact native checkpoint semantics."""
from functools import partial
from types import SimpleNamespace
import math
import pytest
import torch
from torch.utils.checkpoint import checkpoint
from benchmarks.training_perf.test_small_sft_util50_mlp import load, CPUKernel


@pytest.mark.parametrize('cap,chunk', [((8,9),2048), ((12,0),4096)])
def test_ragged_measured_chunks_preserve_hooks_gradients_and_restore(monkeypatch, cap, chunk):
    fast=load('small_sft_util50_bf16_epilogues.py');fast.gate._kernel=CPUKernel()
    tiled=load('small_sft_util50_bf16_mlp_tiled.py');original_load=tiled.load
    # The outer factory loads the original BF16 binding, whose load callback
    # resolves the fast provider. Substitute only the CUDA arithmetic stand-in.
    def selected(path,name):
        module=original_load(path,name)
        if path.name=='small_sft_util50_bf16_mlp.py':
            original=module.load
            module.load=lambda p,n:fast if p.name=='small_sft_util50_bf16_epilogues.py' else original(p,n)
        return module
    monkeypatch.setattr(tiled,'load',selected)
    monkeypatch.setattr(torch.cuda,'get_device_capability',lambda:cap)
    class MLP(torch.nn.Module):
        def __init__(self):
            super().__init__();self.gate_proj=torch.nn.Linear(5,11,bias=False);self.up_proj=torch.nn.Linear(5,11,bias=False)
            self.down_proj=torch.nn.Linear(11,5,bias=False);self.act_fn=lambda x:torch.nn.functional.gelu(x,approximate='tanh');self.requires_grad_(False)
        def forward(self,x):return self.down_proj(self.act_fn(self.gate_proj(x))*self.up_proj(x))
    class Layer(torch.nn.Module):
        def __init__(self):super().__init__();self.mlp=MLP()
        def forward(self,x):return x+self.mlp(x*2).tanh()
    class Model(torch.nn.Module):
        def __init__(self):super().__init__();self.layers=torch.nn.ModuleList([Layer(),Layer()])
        def gradient_checkpointing_enable(self):
            for layer in self.layers:layer._gradient_checkpointing_func=partial(checkpoint,use_reentrant=False)
    torch.manual_seed(40);model=Model().to(dtype=torch.bfloat16)
    x=torch.randn(1,4103,5,dtype=torch.bfloat16,requires_grad=True);incoming=torch.randn_like(x);native=x
    for layer in model.layers:native=layer(native)
    expected=torch.autograd.grad(native,x,incoming)[0];calls=[]
    hooks=[m.register_forward_hook(lambda m,a,o:calls.append(a[0].shape[1])) for m in model.modules() if isinstance(m,torch.nn.Linear)]
    forward,enable=MLP.forward,Model.gradient_checkpointing_enable
    with tiled.binding(torch,SimpleNamespace(Gemma4TextModel=Model,Gemma4TextMLP=MLP),enabled=True) as state:
        model.gradient_checkpointing_enable();y=x
        for layer in model.layers:y=layer._gradient_checkpointing_func(layer,y)
        actual=torch.autograd.grad(y,x,incoming)[0]
        assert torch.equal(y,native) and torch.equal(actual,expected)
        assert state['saved']==state['reused']==2 and state['bytes']==0
    assert len(calls)==6*math.ceil(4103/chunk) and sum(calls)==6*4103
    assert MLP.forward is forward and Model.gradient_checkpointing_enable is enable
    for hook in hooks:hook.remove()
