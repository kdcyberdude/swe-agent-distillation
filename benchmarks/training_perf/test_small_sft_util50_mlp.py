"""BF16 epilogue binding preserves checkpoint/hooks/cache ownership; CUDA math gated separately."""
import importlib.util
from pathlib import Path
from functools import partial
from types import SimpleNamespace
import torch
from torch.utils.checkpoint import checkpoint

H = Path(__file__).with_name('research')


def load(filename):
    p = H / filename;spec = importlib.util.spec_from_file_location('bf16_test_'+filename, p)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


class CPUKernel:
    def __getitem__(self, grid):
        def run(g, u, dm, y, dg, du, count, backward, block, **kwargs):
            act = torch.nn.functional.gelu(g, approximate='tanh')
            if backward:
                dg.copy_(torch.ops.aten.gelu_backward(dm*u, g, approximate='tanh'))
                du.copy_(dm*act)
            else:y.copy_(act*u)
        return run


def test_ragged_checkpoint_vjp_linear_hooks_and_binding_restore(monkeypatch):
    fast = load('small_sft_util50_bf16_epilogues.py');fast.gate._kernel = CPUKernel()
    binding = load('small_sft_util50_bf16_mlp.py');original_load = binding.load
    monkeypatch.setattr(binding, 'load', lambda path, name: fast if path.name == 'small_sft_util50_bf16_epilogues.py' else original_load(path, name))
    class MLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj=torch.nn.Linear(5,11,bias=False);self.up_proj=torch.nn.Linear(5,11,bias=False)
            self.down_proj=torch.nn.Linear(11,5,bias=False);self.act_fn=lambda x:torch.nn.functional.gelu(x,approximate='tanh')
            self.requires_grad_(False)
        def forward(self,x):return self.down_proj(self.act_fn(self.gate_proj(x))*self.up_proj(x))
    class Layer(torch.nn.Module):
        def __init__(self):super().__init__();self.mlp=MLP()
        def forward(self,x):return x+self.mlp(x*2).tanh()
    class Model(torch.nn.Module):
        def __init__(self):super().__init__();self.layers=torch.nn.ModuleList([Layer(),Layer()])
        def gradient_checkpointing_enable(self):
            for layer in self.layers:layer._gradient_checkpointing_func=partial(checkpoint,use_reentrant=False)
    torch.manual_seed(40);model=Model().to(dtype=torch.bfloat16)
    x=torch.randn(1,1031,5,dtype=torch.bfloat16,requires_grad=True);incoming=torch.randn_like(x)
    native=x
    for layer in model.layers:native=layer(native)
    expected=torch.autograd.grad(native,x,incoming)[0]
    calls=[];handles=[m.register_forward_hook(lambda m,a,o:calls.append((a[0].shape,a[0].dtype))) for m in model.modules() if isinstance(m,torch.nn.Linear)]
    forward,enable=MLP.forward,Model.gradient_checkpointing_enable
    gemma=SimpleNamespace(Gemma4TextModel=Model,Gemma4TextMLP=MLP)
    flag=torch.backends.cuda.matmul.allow_fp16_accumulation
    with binding.binding(torch,gemma,enabled=True) as state:
        model.gradient_checkpointing_enable();y=x
        for layer in model.layers:y=layer._gradient_checkpointing_func(layer,y)
        actual=torch.autograd.grad(y,x,incoming)[0]
        assert torch.equal(native,y) and torch.equal(actual,expected)
        assert state['saved']==state['reused']==2 and state['bytes']==0 and not state['outputs']
    assert MLP.forward is forward and Model.gradient_checkpointing_enable is enable
    assert len(calls)==12 and {dtype for _,dtype in calls}=={torch.bfloat16}
    assert all('forward' not in m.__dict__ for m in model.modules() if isinstance(m,torch.nn.Linear))
    assert torch.backends.cuda.matmul.allow_fp16_accumulation==flag
    for handle in handles:handle.remove()
