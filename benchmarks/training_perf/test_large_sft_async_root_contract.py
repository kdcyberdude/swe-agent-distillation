from types import SimpleNamespace

from benchmarks.training_perf import large_sft_async_cache as pipeline
from benchmarks.training_perf.test_large_sft_async_cache import Cuda


def test_actual_autograd_hook_saves_after_forward_and_accepts_early_exact_copy():
    import torch
    manager = pipeline.Manager(SimpleNamespace(cuda=Cuda()),
        SimpleNamespace(backend=SimpleNamespace(owner=SimpleNamespace(device='cuda'))),0)
    row,trace = dict(objective=0,layer=0),[]
    def early(value):
        trace.append('early_copy')
        return value.device,value.detach().clone(),{}
    manager.register(row,early)
    class Group(torch.autograd.Function):
        @staticmethod
        def forward(ctx,value):
            ctx.save_for_backward(value)
            trace.append('layer_begin')
            manager.start(0,value)
            result = value*2
            trace.append('layer_end')
            return result
        @staticmethod
        def backward(ctx,incoming):
            saved, = ctx.saved_tensors
            assert torch.equal(saved,value.detach())
            return incoming*2
    def completed(value):
        trace.append('autograd_save')
        return manager.complete(row,value)
    value = torch.randn(1,4,5376,dtype=torch.bfloat16,requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(completed,lambda packet:packet[1]):
        result = Group.apply(value)
    assert trace == ['layer_begin','early_copy','layer_end','autograd_save']
    gradient, = torch.autograd.grad(result,value,torch.ones_like(result))
    assert torch.equal(gradient,torch.full_like(value,2))
