"""Optional fused forward plus dual-BF16 fused-pack VJP/global query512.

Independent FP32 P/dP/delta/dS, original high/residual contractions, ordered KV
sums and local carry remain. Global query512/KV batch1 changes reduction
partition; fresh CUDA numerical/performance qualification is required.
"""
import ast
from types import FunctionType, SimpleNamespace

try:
    from . import large_sft_hybrid_attention as hybrid
    from . import large_sft_batched_fused_attention as backward
    from . import large_sft_batched_attention as lifecycle
except ImportError:
    import large_sft_hybrid_attention as hybrid
    import large_sft_batched_fused_attention as backward
    import large_sft_batched_attention as lifecycle

LENGTHS = backward.LENGTHS
SEAMS = (
    ('    tile = 256 if window is None else 1024\n',
     '    tile = 512 if window is None else 1024\n'),
    ('    batch_size = 2 if window is None else 4\n',
     '    batch_size = 1 if window is None else 4\n'),
)


def source():
    original = backward.source()
    changed = original
    for before, after in SEAMS:
        if changed.count(before) != 1 or after in changed:
            raise ValueError("One exact global query/batch seam required")
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(SEAMS):
        inverse = inverse.replace(after, before, 1)
    if inverse != original:
        raise ValueError("Whole fused dual-BF16 source inverse failed")
    ast.parse(changed)
    return changed


def _backward_create(torch, *, enabled=False):
    factory = FunctionType(backward.create.__code__,
        dict(backward.create.__globals__, source=source), "fused512_vjp_create",
        backward.create.__defaults__, backward.create.__closure__)
    return factory(torch, enabled=enabled)


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError("Explicit hybrid fused512 admission required")
    factory = FunctionType(hybrid.create.__code__,
        dict(hybrid.create.__globals__, accurate=SimpleNamespace(
            create=_backward_create, _empty_fill=lifecycle._empty_fill)),
        "hybrid_fused512_create", hybrid.create.__defaults__, hybrid.create.__closure__)
    core = factory(torch, enabled=True)
    core.candidate_arithmetic = "Fused forward; independent FP32 ideal-attention dual-BF16 high/residual VJP with unchanged separate-rounding fused dS pack; global query512/KV batch1, local query1024/KV batch4"
    return core
