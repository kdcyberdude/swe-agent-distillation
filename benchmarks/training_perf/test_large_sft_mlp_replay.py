from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from benchmarks.training_perf import large_sft_mlp_replay as candidate
from benchmarks.training_perf import large_sft_mlp_replay_run as worker


@pytest.mark.parametrize('checkpointed', [False, True])
def test_frozen_mlp_backward_preserves_original_chunked_bf16_derivative(checkpointed):
    torch.manual_seed(7)
    module = torch.nn.Module()
    module.gate = torch.nn.Linear(8, 16, bias=False).bfloat16()
    module.up = torch.nn.Linear(8, 16, bias=False).bfloat16()
    module.down = torch.nn.Linear(16, 8, bias=False).bfloat16()
    module.requires_grad_(False)
    module._original_forward = lambda self,x: self.down(torch.nn.functional.gelu(self.gate(x), approximate='tanh') * self.up(x))
    def original(inputs):
        return torch.cat([checkpoint(module._original_forward,module,x,use_reentrant=False,preserve_rng_state=False)
                          for x in inputs.split(1024,dim=-2)],dim=-2)
    operation = candidate.function(torch,module,original,lambda x,compute:compute())
    x = torch.randn(1,1031,8).bfloat16().requires_grad_()
    incoming = torch.randn_like(x)
    reference = original(x)
    reference_grad, = torch.autograd.grad(reference,x,incoming)
    actual = checkpoint(operation.apply,x,use_reentrant=False,preserve_rng_state=False) if checkpointed else operation.apply(x)
    gradient, = torch.autograd.grad(actual,x,incoming)
    torch.testing.assert_close(actual,reference,rtol=0,atol=0)
    torch.testing.assert_close(gradient,reference_grad,rtol=0,atol=0)


def test_replay_checks_exact_inputs_consumes_output_and_restores_methods():
    torch.manual_seed(7)
    modules = [torch.nn.Linear(8,8,bias=False).bfloat16().requires_grad_(False) for _ in range(60)]
    for module in modules:
        module._original_forward = lambda self,x: torch.nn.functional.linear(x,self.weight)
    policy = SimpleNamespace(text_model=SimpleNamespace(layers=[
        SimpleNamespace(mlp=m,gradient_checkpointing=True) for m in modules]))
    weights = SimpleNamespace(cursor=SimpleNamespace(stage='recompute',window=(0,4)))
    originals = [m.forward for m in modules]
    inputs = torch.randn(1,13,8).bfloat16().requires_grad_()
    with candidate.binding(policy,torch,weights,enabled=True) as stats:
        first = modules[3](inputs)
        weights.cursor.stage = 'inner_backward'
        second = modules[3](inputs.detach().clone().requires_grad_())
        torch.testing.assert_close(first,second,rtol=0,atol=0)
        assert stats['replay_hits'] == stats['native_input_checks'] == 1
    assert stats['restored'] and all(m.forward == old for m,old in zip(modules,originals))


def test_composed_replay_runner_preserves_retained_checkpoint_seams():
    import inspect
    function = worker.make_run(dict(norm_native_reductions=False),SimpleNamespace(),object())
    assert function.sft600_source_inverse_verified
    private = inspect.getclosurevars(function).nonlocals['function']
    assert {'_mlp_replay','_write_mlp_replay'} <= set(private.__code__.co_names)
