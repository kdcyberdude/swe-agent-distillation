"""MLP replay with the original down-projection VJP and no unused down output.

During derivative reconstruction the final frozen linear's value is unused.
Its original guarded native backward still supplies exactly the same input VJP.
"""
from contextlib import contextmanager
import inspect
from types import FunctionType, MethodType, SimpleNamespace

try:
    from . import large_sft_mlp_replay as parent
except ImportError:
    import large_sft_mlp_replay as parent


@contextmanager
def down_vjp_only(torch, module, weights):
    down = module.down_proj
    original = down.forward
    native = inspect.getclosurevars(original.__func__).nonlocals['function']
    assert native.__name__ == 'OwnerFixedBase' and down.bias is None
    spec = down._actor_native_marlin_spec
    assert spec['stem'].endswith('.mlp.down_proj')
    owner = weights.backend.owner
    class DownVJP(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inputs):
            ctx.native = SimpleNamespace(spec=dict(spec), owner_generation=owner.generation,
                                         needs_input_grad=(ctx.needs_input_grad[0],False))
            return torch.empty((*inputs.shape[:-1],spec['shape'][0]),device=inputs.device,dtype=inputs.dtype)
        @staticmethod
        def backward(ctx, incoming):
            result, unused = native.backward(ctx.native, incoming)
            assert unused is None
            return result
    replacement = MethodType(lambda self,x:DownVJP.apply(x),down)
    down.forward = replacement
    try:
        yield
    finally:
        assert down.forward is replacement
        down.forward = original


@contextmanager
def binding(policy, torch, weights, *, enabled=False):
    def function(torch, module, original, choose_cache):
        operation = parent.function(torch,module,original,choose_cache)
        def derivative(ctx, incoming):
            assert not torch.is_grad_enabled()
            (inputs,) = ctx.saved_tensors
            result = torch.empty_like(inputs)
            for start in range(0, inputs.shape[-2], 1024):
                with torch.enable_grad(), down_vjp_only(torch,module,weights):
                    part = inputs[...,start:start+1024,:].detach().requires_grad_()
                    value = module._original_forward(module,part)
                    gradient, = torch.autograd.grad(value,part,incoming[...,start:start+1024,:])
                result[...,start:start+1024,:].copy_(gradient)
            return result
        operation.backward = staticmethod(derivative)
        return operation
    bind = FunctionType(parent.binding.__wrapped__.__code__,
        {**vars(parent),'function':function}, 'binding')
    bind.__kwdefaults__ = parent.binding.__wrapped__.__kwdefaults__
    with contextmanager(bind)(policy,torch,weights,enabled=enabled) as stats:
        yield stats
    if weights.backend.owner.device.type == 'cuda':
        torch.cuda.empty_cache()
        stats['inactive_cache_released_after_update'] = True
    stats['unused_backward_down_outputs_removed'] = True
