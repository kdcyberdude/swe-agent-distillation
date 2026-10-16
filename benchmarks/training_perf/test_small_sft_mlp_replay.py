"""Exact original arithmetic through nested checkpoint replay and shared inputs."""
from contextlib import contextmanager, nullcontext
from functools import partial
from types import SimpleNamespace
import torch
import pytest
from torch.utils.checkpoint import checkpoint
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('small_sft_mlp_replay', Path(__file__).with_name('small_sft_mlp_replay.py'))
candidate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidate)


@pytest.mark.parametrize("dtype",[torch.float32,torch.bfloat16])
def test_native_output_and_input_vjp_are_exact(dtype):
    torch.manual_seed(40)
    class MLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj=torch.nn.Linear(12,23,bias=False)
            self.up_proj=torch.nn.Linear(12,23,bias=False)
            self.down_proj=torch.nn.Linear(23,12,bias=False)
            self.act_fn=lambda x:torch.nn.functional.gelu(x,approximate="tanh")
        def forward(self,x):
            return self.down_proj(self.act_fn(self.gate_proj(x))*self.up_proj(x))
    module=MLP().to(dtype=dtype).requires_grad_(False)
    x=torch.randn(1,1031,12,dtype=dtype,requires_grad=True)
    incoming=torch.randn_like(x)
    y=torch.cat([checkpoint(module,p,use_reentrant=False) for p in x.split(1024,dim=1)],dim=1)
    native_grad=torch.autograd.grad(y.square(),x,incoming)[0]
    state=dict(outputs={},replay=False,bytes=0,peak_bytes=0,max_bytes=2**20,saved=0,reused=0)
    apply=candidate.make_forward(torch,MLP.forward,state)
    @contextmanager
    def replay():
        state['replay']=True
        try:yield
        finally:state['replay']=False
    z=checkpoint(lambda x:apply(module,x).square(),x,use_reentrant=False,
                 context_fn=lambda:(nullcontext(),replay()))
    assert all(v.grad_fn is None for v in state["outputs"].values())
    grad=torch.autograd.grad(z,x,incoming)[0]
    assert torch.equal(z,y.square())
    assert torch.equal(grad,native_grad)
    assert state['saved']==state['reused']==1
    assert not state['outputs'] and state['bytes']==0


def test_binding_composes_existing_checkpoint_context_and_restores():
    class MLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj=torch.nn.Linear(5,11,bias=False)
            self.up_proj=torch.nn.Linear(5,11,bias=False)
            self.down_proj=torch.nn.Linear(11,5,bias=False)
            self.act_fn=lambda x:torch.nn.functional.gelu(x,approximate="tanh")
            self.requires_grad_(False)
        def forward(self,x):return self.down_proj(self.act_fn(self.gate_proj(x))*self.up_proj(x))
    class Layer(torch.nn.Module):
        def __init__(self):super().__init__();self.mlp=MLP()
        def forward(self,x):return x+self.mlp(x*2).tanh()  # Fresh MLP input, as after Gemma pre-FFN norm.
    contexts=[]
    @contextmanager
    def observed(label):
        contexts.append(label)
        yield
    class Model(torch.nn.Module):
        def __init__(self):super().__init__();self.layers=torch.nn.ModuleList([Layer(),Layer()])
        def gradient_checkpointing_enable(self):
            for layer in self.layers:
                layer._gradient_checkpointing_func=partial(checkpoint,use_reentrant=False,
                    context_fn=lambda:(observed('forward'),observed('replay')))
    gemma=SimpleNamespace(Gemma4TextModel=Model,Gemma4TextMLP=MLP)
    original=MLP.forward;enable=Model.gradient_checkpointing_enable
    model=Model();x=torch.randn(1,11,5,requires_grad=True);g=torch.randn_like(x)
    native=x
    for layer in model.layers:native=layer(native)
    dg=torch.autograd.grad(native,x,g)[0]
    with candidate.binding(torch,gemma,enabled=True) as state:
        model.gradient_checkpointing_enable()
        y=x
        for layer in model.layers:y=layer._gradient_checkpointing_func(layer,y)
        actual=torch.autograd.grad(y,x,g)[0]
        assert torch.equal(native,y) and torch.equal(actual,dg)
        assert state['saved']==state['reused']==2 and not state['outputs']
    assert MLP.forward is original and Model.gradient_checkpointing_enable is enable
    assert contexts==['forward','forward','replay','replay']
