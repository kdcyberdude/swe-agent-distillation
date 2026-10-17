"""Online dual-BF16 forward with natural-logit centering before exp2 scaling.

Keep scores/maxima in their original FP32 units; multiply their differences
by log2(e). This avoids cancellation from subtracting already-scaled logits.
The online reduction and represented probability contractions still differ
from native forward, so full fixed numerical and training gates are required.
"""
from functools import lru_cache
from types import FunctionType

try:
    from . import large_sft_dual_flash_forward as parent
except ImportError:
    import large_sft_dual_flash_forward as parent

SEAMS = (
    ('scores=tl.where(legal,scores*1.4426950408889634,-float("inf"))',
     'scores=tl.where(legal,scores,-float("inf"))'),
    ('tl.exp2(maximum-safe_maximum)',
     'tl.exp2((maximum-safe_maximum)*1.4426950408889634)'),
    ('tl.exp2(scores-safe_maximum[:,None])',
     'tl.exp2((scores-safe_maximum[:,None])*1.4426950408889634)'))


def source():
    original = parent.KERNEL_SOURCE
    changed = original
    for before,after in SEAMS:
        assert changed.count(before) == 1
        changed = changed.replace(before,after,1)
    inverse = changed
    for before,after in reversed(SEAMS):inverse = inverse.replace(after,before,1)
    assert inverse == original
    return changed


@lru_cache(maxsize=1)
def bind_kernel():
    function = FunctionType(parent.bind_kernel.__wrapped__.__code__,
        {**vars(parent),'KERNEL_SOURCE':source(),'__file__':__file__},'bind_kernel')
    return function()


def create(torch,*,enabled=False):
    function = FunctionType(parent.create.__code__,{**vars(parent),'bind_kernel':bind_kernel},
        'create',parent.create.__defaults__)
    function.__kwdefaults__ = parent.create.__kwdefaults__
    core = function(torch,enabled=enabled)
    core.candidate_arithmetic += '; original-logit centering before exp2 conversion'
    return core
