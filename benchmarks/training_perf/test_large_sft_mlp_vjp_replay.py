from types import MethodType,SimpleNamespace

import torch
from torch.utils.checkpoint import checkpoint

from benchmarks.training_perf import large_sft_mlp_replay as mlp
from benchmarks.training_perf import large_sft_mlp_vjp_replay as candidate
from benchmarks.training_perf import large_sft_mlp_vjp_run as worker


def test_unused_down_output_removal_preserves_original_bf16_native_vjp():
    torch.manual_seed(7)
    module = torch.nn.Module()
    module.gate_proj = torch.nn.Linear(8,16,bias=False).bfloat16().requires_grad_(False)
    module.up_proj = torch.nn.Linear(8,16,bias=False).bfloat16().requires_grad_(False)
    module.down_proj = torch.nn.Linear(16,8,bias=False).bfloat16().requires_grad_(False)
    down = module.down_proj
    weight = down.weight.detach()
    spec = dict(stem='model.language_model.layers.0.mlp.down_proj',shape=(8,16))
    down._actor_native_marlin_spec = spec
    calls = dict(forward=0,backward=0)
    class OwnerFixedBase(torch.autograd.Function):
        @staticmethod
        def forward(ctx,inputs,spec):
            ctx.spec=spec;ctx.owner_generation=7
            calls['forward']+=1
            return inputs@weight.T
        @staticmethod
        def backward(ctx,incoming):
            assert ctx.owner_generation==7 and ctx.spec==spec and ctx.needs_input_grad[0]
            calls['backward']+=1
            return incoming.reshape(-1,8).matmul(weight).reshape(*incoming.shape[:-1],16),None
    def install(function):
        def forward(self,inputs):
            return function.apply(inputs,self._actor_native_marlin_spec)
        down.forward=MethodType(forward,down)
    install(OwnerFixedBase)
    module._original_forward=lambda self,x:self.down_proj(
        torch.nn.functional.gelu(self.gate_proj(x),approximate='tanh')*self.up_proj(x))
    def original(inputs):
        return torch.cat([checkpoint(module._original_forward,module,x,use_reentrant=False,preserve_rng_state=False)
            for x in inputs.split(1024,dim=-2)],dim=-2)
    inputs=torch.randn(1,1031,8).bfloat16().requires_grad_();incoming=torch.randn_like(inputs)
    reference=original(inputs);expected,=torch.autograd.grad(reference,inputs,incoming)
    operation=mlp.function(torch,module,original,lambda x,compute:compute())
    actual=checkpoint(operation.apply,inputs,use_reentrant=False,preserve_rng_state=False)
    before=dict(calls)
    weights=SimpleNamespace(backend=SimpleNamespace(owner=SimpleNamespace(generation=7)))
    with candidate.down_vjp_only(torch,module,weights):
        gradient,=torch.autograd.grad(actual,inputs,incoming)
    torch.testing.assert_close(actual,reference,atol=0,rtol=0)
    torch.testing.assert_close(gradient,expected,atol=0,rtol=0)
    assert calls['forward']==before['forward'] and calls['backward']==before['backward']+2


def test_binding_resolves_checkpoint_inputs_before_omitting_unused_linear_values():
    torch.manual_seed(11)
    modules = []
    owner = SimpleNamespace(generation=7,device=torch.device('cpu'))
    class OwnerFixedBase(torch.autograd.Function):
        @staticmethod
        def forward(ctx,inputs,spec):
            ctx.spec=spec;ctx.owner_generation=7
            return inputs@spec['weight'].T
        @staticmethod
        def backward(ctx,incoming):
            assert ctx.owner_generation==7
            return incoming.reshape(-1,8).matmul(ctx.spec['weight']).reshape(*incoming.shape[:-1],16),None
    def install(down,function):
        def forward(self,inputs):
            return function.apply(inputs,self._actor_native_marlin_spec)
        down.forward=MethodType(forward,down)
    for i in range(60):
        module=torch.nn.Module()
        module.gate_proj=torch.nn.Linear(8,16,bias=False).bfloat16().requires_grad_(False)
        module.up_proj=torch.nn.Linear(8,16,bias=False).bfloat16().requires_grad_(False)
        module.down_proj=torch.nn.Linear(16,8,bias=False).bfloat16().requires_grad_(False)
        module.down_proj._actor_native_marlin_spec=dict(stem=f'model.language_model.layers.{i}.mlp.down_proj',
            shape=(8,16),weight=module.down_proj.weight.detach())
        install(module.down_proj,OwnerFixedBase)
        module._original_forward=lambda self,x:self.down_proj(
            torch.nn.functional.gelu(self.gate_proj(x),approximate='tanh')*self.up_proj(x))
        def forward(self,inputs):
            pieces=[]
            for part in inputs.split(1024,dim=-2):
                value=checkpoint(self._original_forward,self,part,use_reentrant=False,preserve_rng_state=False)
                pieces.append(value)
            return pieces[0] if len(pieces)==1 else torch.cat(pieces,dim=-2)
        module.forward=MethodType(forward,module)
        modules.append(module)
    policy=SimpleNamespace(text_model=SimpleNamespace(layers=[
        SimpleNamespace(mlp=m,gradient_checkpointing=True) for m in modules]))
    weights=SimpleNamespace(cursor=SimpleNamespace(stage='forward',window=('forward',0)),
                            backend=SimpleNamespace(owner=owner))
    def decoder(x):
        hidden=modules[0](x)
        return x+(hidden.float()*torch.rsqrt(hidden.float().square().mean(-1,keepdim=True)+1e-6)).bfloat16()
    inputs=torch.randn(1,17,8).bfloat16().requires_grad_();incoming=torch.randn_like(inputs)
    reference=checkpoint(decoder,inputs,use_reentrant=False,preserve_rng_state=False)
    expected,=torch.autograd.grad(reference,inputs,incoming)
    with candidate.binding(policy,torch,weights,enabled=True) as stats:
        actual=checkpoint(decoder,inputs,use_reentrant=False,preserve_rng_state=False)
        gradient,=torch.autograd.grad(actual,inputs,incoming)
    torch.testing.assert_close(actual,reference,atol=0,rtol=0)
    torch.testing.assert_close(gradient,expected,atol=0,rtol=0)
    assert stats['restored'] and stats['unused_backward_down_outputs_removed']


def test_down_vjp_worker_composes_with_retained_group_protocol():
    function=worker.make_run(dict(norm_native_reductions=False),SimpleNamespace(),object())
    assert function.sft600_source_inverse_verified
