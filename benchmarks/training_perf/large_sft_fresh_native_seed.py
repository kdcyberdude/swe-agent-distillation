"""Preserve the native replicated-LoRA loader with an explicit seed7 or11.

Only the existing CPU Generator seed changes. Original checkpoint loading,
BF16 casts, FSDP ignored-parameter seam and layer-scalar precedence remain.
This CPU foundation is neither GPU admission nor training-quality evidence.
"""
import inspect
from types import FunctionType,SimpleNamespace


def source(original,seed):
    assert type(seed) is int and seed in (7,11)
    original_source=inspect.getsource(original)
    before='torch.Generator(device="cpu").manual_seed(7)'
    after=f'torch.Generator(device="cpu").manual_seed({seed})'
    assert original_source.count(before)==1
    changed=original_source.replace(before,after,1)
    assert changed.replace(after,before,1)==original_source
    return changed


def initialize(scheduler,original,fully_shard,*,seed):
    changed=source(original,seed)
    def getsource(function):
        assert function is original
        return changed
    # Keep the scheduler's AST import seam and complete inverse check intact.
    bound=FunctionType(scheduler.ignored_init.__code__,{**scheduler.ignored_init.__globals__,
        'inspect':SimpleNamespace(getsource=getsource)},'ignored_init')
    bound.__kwdefaults__=scheduler.ignored_init.__kwdefaults__
    return bound(original,fully_shard,enabled=True)
