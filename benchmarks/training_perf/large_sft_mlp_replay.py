"""Frozen chunked MLP input VJP with one exact replay output per group.

The backward reconstructs the original expression one 1024-token tile at a
time. No dense weights or full MLP intermediates survive between calls.
"""
from contextlib import contextmanager
from types import MethodType


def function(torch, module, original, choose_cache):
    class FrozenMLP(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inputs):
            ctx.save_for_backward(inputs)
            return choose_cache(inputs, lambda: original(inputs))

        @staticmethod
        def backward(ctx, incoming):
            assert not torch.is_grad_enabled(), 'First-order frozen MLP input VJP only'
            (inputs,) = ctx.saved_tensors
            result = torch.empty_like(inputs)
            for start in range(0, inputs.shape[-2], 1024):
                with torch.enable_grad():
                    part = inputs[..., start:start+1024, :].detach().requires_grad_()
                    value = module._original_forward(module, part)
                    gradient, = torch.autograd.grad(value, part, incoming[..., start:start+1024, :])
                result[..., start:start+1024, :].copy_(gradient)
            return result
    return FrozenMLP


@contextmanager
def binding(policy, torch, weights, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit frozen MLP replay admission required')
    layers = policy.text_model.layers
    assert len(layers) == 60
    selected = {max(i for i in range(start, start+4) if layers[i].gradient_checkpointing)
                for start in range(0, 60, 4)}
    stats = dict(saved_outputs=0, replay_hits=0, native_input_checks=0,
                 maximum_cache_bytes=0, selected_layers=sorted(selected), restored=False)
    cache = {}
    restores = []
    for index, layer in enumerate(layers):
        module = layer.mlp
        assert all(not p.requires_grad for p in module.parameters())
        original = module.forward
        def choose(inputs, compute, _index=index):
            stage = weights.cursor.stage
            if _index not in selected or stage not in ('recompute', 'inner_backward'):
                return compute()
            window = tuple(weights.cursor.window)
            if stage == 'recompute':
                assert not cache, 'Only one MLP output per active four-layer group'
                value = compute()
                kept = (inputs.detach(), value.detach())
                size = sum(x.numel()*x.element_size() for x in kept)
                assert size <= 2*32768*5376*2
                cache.update(layer=_index, window=window, values=kept,
                             versions=tuple(x._version for x in kept))
                stats['saved_outputs'] += 1
                stats['maximum_cache_bytes'] = max(stats['maximum_cache_bytes'], size)
                return value
            if cache:
                assert cache['layer'] == _index and cache['window'] == window
                previous, value = cache['values']
                assert tuple(x._version for x in (previous,value)) == cache['versions']
                assert torch.equal(previous, inputs), 'Replay input BF16 bytes must match'
                stats['native_input_checks'] += 1
                stats['replay_hits'] += 1
                cache.clear()
                return value
            return compute()
        operation = function(torch, module, original, choose)
        def forward(_module, inputs, _operation=operation, _original=original):
            if torch.is_grad_enabled() and inputs.requires_grad:
                return _operation.apply(inputs)
            return _original(inputs)
        replacement = MethodType(forward, module)
        module.forward = replacement
        restores.append((module, original, replacement))
    try:
        yield stats
        assert not cache, 'Every retained replay output must be consumed'
    finally:
        cache.clear()
        for module, original, replacement in reversed(restores):
            assert module.forward is replacement
            module.forward = original
        stats['restored'] = True
