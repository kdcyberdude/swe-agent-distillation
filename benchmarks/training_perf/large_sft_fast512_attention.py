"""Optional fused-forward/single-BF16 VJP with global query512/KV batch1.

Global probability planes retain the fast256 batch2 element bound. Larger
query reductions change arithmetic grouping; fresh qualification is required.
No framework or CUDA access occurs at import.
"""
import ast
from types import FunctionType, ModuleType, SimpleNamespace

try:
    from . import large_sft_fast_attention as fast
    from . import large_sft_single_attention as single
except ImportError:
    import large_sft_fast_attention as fast
    import large_sft_single_attention as single

LENGTHS = single.LENGTHS
SEAMS = (
    ('    tile = 256 if window is None else 1024\n',
     '    tile = 512 if window is None else 1024\n'),
    ('    batch_size = 2 if window is None else 4\n',
     '    batch_size = 1 if window is None else 4\n'),
)


def source():
    original = single.source()
    changed = original
    for before, after in SEAMS:
        if changed.count(before) != 1 or after in changed:
            raise ValueError("One exact global query/batch seam required")
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(SEAMS):
        inverse = inverse.replace(after, before, 1)
    if inverse != original:
        raise ValueError("Whole single-BF16 source inverse failed")
    ast.parse(changed)
    return changed


def _backward_create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError("Explicit fast512 VJP admission required")
    module = ModuleType("fast512_single_core")
    module.__package__ = __package__
    exec(compile(source(), __file__ + ":global512_core", "exec"), module.__dict__)
    return module.create(torch, enabled=True)


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError("Explicit fast512 attention admission required")
    # A private globals mapping preserves the existing fast forward composition.
    factory = FunctionType(fast.create.__code__,
        dict(fast.create.__globals__, single=SimpleNamespace(create=_backward_create)),
        "fast512_create", fast.create.__defaults__, fast.create.__closure__)
    core = factory(torch, enabled=True)
    core.candidate_arithmetic += "; global query512/KV batch1; local query1024/KV batch4 unchanged"
    return core
