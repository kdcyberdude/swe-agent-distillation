"""PLE replay preserves native boundaries and upstream gradients without saving token identity."""
from types import SimpleNamespace
import pytest
import torch
from benchmarks.training_perf.test_small_sft_util50_mlp import load


@pytest.mark.parametrize('dtype',[torch.float64,torch.bfloat16])
def test_context_replay_exact_output_and_upstream_vjp_and_restore(dtype):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__();self.per_layer_model_projection=torch.nn.Linear(5,21,bias=False)
            self.per_layer_projection_norm=torch.nn.RMSNorm(7,eps=1e-6)
            self.hidden_size_per_layer_input=7;self.per_layer_input_scale=.7071067811865476
            self.requires_grad_(False)
        def project_per_layer_inputs(self,x,identity=None):
            p=(self.per_layer_model_projection(x)*.4472135954999579).reshape(1,19,3,7)
            p=self.per_layer_projection_norm(p)
            return p if identity is None else (p+identity)*self.per_layer_input_scale
    torch.manual_seed(40);model=Model().to(dtype=dtype);x=torch.randn(1,19,5,dtype=dtype,requires_grad=True)
    identity=torch.randn(1,19,3,7,dtype=dtype);gradient=torch.randn_like(identity)
    expected=model.project_per_layer_inputs(x,identity);dx=torch.autograd.grad(expected,x,gradient)[0]
    original=Model.project_per_layer_inputs;module=load('small_sft_util50_ple_replay.py');saved=[]
    def pack(tensor):saved.append(tensor);return tensor
    with module.binding(torch,SimpleNamespace(Gemma4TextModel=Model)) as state:
        with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
            actual=model.project_per_layer_inputs(x,identity)
        assert all(t.numel()==0 or t.data_ptr()==x.data_ptr()for t in saved)
        actual_dx=torch.autograd.grad(actual,x,gradient)[0]
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        torch.testing.assert_close(actual_dx,dx,rtol=0,atol=0)
        assert state['calls']==1 and state['context_evaluations']==2 and state['input_requires_grad']
    assert Model.project_per_layer_inputs is original
