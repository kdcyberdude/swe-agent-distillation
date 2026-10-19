"""Copy the native dynamic KV prefix without sharing mutable branch state.

This is a cache-lifetime prototype, not an actor binding. A CPU copy can retain
one prefill between the two responses of an unchanged policy/group. Promotion
requires actual full-context logits/cache checks and measured transfer costs.
Any reused prefill must receive zero executed-FLOP credit on the second branch.
"""
import copy


def copy_prefix(torch, cache, device):
    from transformers.cache_utils import DynamicCache, DynamicLayer, DynamicSlidingWindowLayer

    if torch.is_grad_enabled() or type(cache) is not DynamicCache or cache.offloading:
        raise ValueError('Inference-only native non-offloading DynamicCache required')
    if not cache.layers or any(type(layer) not in (DynamicLayer, DynamicSlidingWindowLayer)
                               or not layer.is_initialized for layer in cache.layers):
        raise ValueError('Every native dynamic cache layer must be initialized')
    device = torch.device(device)
    result = copy.copy(cache)
    result.layers = []
    for layer in cache.layers:
        if type(layer) is DynamicSlidingWindowLayer and layer.record_past:
            raise ValueError('Native sliding-window state without past recording required')
        saved = copy.copy(layer)
        # Copy window metadata tensors too. copy=True isolates CPU-to-CPU tests
        # and ensures neither decoded branch can mutate the retained prefix.
        for name, value in vars(layer).items():
            if isinstance(value, torch.Tensor):
                setattr(saved, name, value.detach().to(device=device, copy=True))
        saved.device = device
        result.layers.append(saved)
    return result


def tensor_bytes(cache):
    """Logical cache bytes; sliding views must not charge their full backing store."""
    return sum(value.numel() * value.element_size()
               for layer in cache.layers for value in (layer.keys, layer.values))
