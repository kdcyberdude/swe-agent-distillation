"""Opt-in parallel key-split D512 VJP; local FlashAttention stays unchanged.

The installed ATen backward clamps32 requested key splits to its supported
bound. Parallel FP32 query-gradient accumulation is nondeterministic; numerical
accuracy and repeatability must be qualified separately before training use.
"""
import inspect
from types import FunctionType

import large_sft_attention as base

BEFORE = 'num_splits_key=1, shared_storage_dqdkdv=False'
AFTER = 'num_splits_key=32, shared_storage_dqdkdv=False'


def source():
    original = inspect.getsource(base._efficient)
    if original.count(BEFORE) != 1 or AFTER in original:
        raise ValueError('Exact ATen key-split admission seam required')
    changed = original.replace(BEFORE, AFTER, 1)
    if changed.replace(AFTER, BEFORE, 1) != original:
        raise ValueError('Whole key-split source inverse failed')
    return changed


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit nondeterministic key-split VJP admission required')
    namespace = dict(vars(base))
    exec(compile(source(), __file__ + ':key_split', 'exec'), namespace)
    split = namespace['_efficient']

    def efficient(torch, q, k, v, incoming=None):
        if incoming is None:
            return base._efficient(torch, q, k, v)
        deterministic = torch.are_deterministic_algorithms_enabled()
        warn = torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(False, warn_only=False)
        try:
            return split(torch, q, k, v, incoming)
        finally:
            torch.use_deterministic_algorithms(deterministic, warn_only=warn)

    factory = FunctionType(base.create.__code__, {**vars(base), '_efficient': efficient})
    factory.__kwdefaults__ = base.create.__kwdefaults__
    result = factory(torch, enabled=True)
    result.requested_key_splits = 32
    result.backward_repeatability_qualified = False
    return result
