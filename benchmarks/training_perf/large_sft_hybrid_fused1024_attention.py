"""Optional precise fused-pack hybrid with global query1024/KV batch1.

Global FP32 probability planes double the query512 sibling's bound. Actual
peak memory, numerical accuracy and performance require admitted GPU checks.
"""
from types import FunctionType

try:
    from . import large_sft_hybrid_fused512_attention as previous
except ImportError:
    import large_sft_hybrid_fused512_attention as previous

LENGTHS = previous.LENGTHS
BEFORE = '    tile = 512 if window is None else 1024\n'
AFTER = '    tile = 1024 if window is None else 1024\n'


def source():
    original = previous.source()
    if original.count(BEFORE) != 1 or AFTER in original:
        raise ValueError("One exact global query1024 seam required")
    changed = original.replace(BEFORE, AFTER, 1)
    if changed.replace(AFTER, BEFORE, 1) != original:
        raise ValueError("Whole query1024 source inverse failed")
    return changed


def _backward_create(torch, *, enabled=False):
    factory = FunctionType(previous._backward_create.__code__,
        dict(previous._backward_create.__globals__, source=source),
        "fused1024_vjp_create", previous._backward_create.__defaults__, previous._backward_create.__closure__)
    return factory(torch, enabled=enabled)


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError("Explicit hybrid fused1024 admission required")
    factory = FunctionType(previous.create.__code__,
        dict(previous.create.__globals__, _backward_create=_backward_create),
        "hybrid_fused1024_create", previous.create.__defaults__, previous.create.__closure__)
    core = factory(torch, enabled=True)
    core.candidate_arithmetic = core.candidate_arithmetic.replace("global query512", "global query1024")
    return core
