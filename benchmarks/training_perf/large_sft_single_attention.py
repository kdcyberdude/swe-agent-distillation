"""Provisional single-BF16 contraction sibling of batched ideal-attention VJP.

QK/P/dP/delta/dS and KV accumulation remain FP32. P/dS contraction operands
are rounded once to BF16; the residual contraction is omitted. This reduces
arithmetic precision and requires fresh numerical/training qualification.
No framework or CUDA access occurs at import.
"""
import ast
import hashlib
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
BASE = HERE / "large_sft_batched_attention.py"
BASE_SHA = "c95e96a725721a4060027bbcff35c1d9f1437ec89435e5440e3b581eba01778d"
LENGTHS = (32078, 32101, 32140, 32142, 32157, 32212, 32768)
SEAMS = (
    ('        low = (value - high.float()).to(torch.bfloat16)\n',
     '        low = high  # Unused alias preserves existing reshape/index call sites.\n'),
    ('        return mm(high, value) + mm(low, value)\n',
     '        return mm(high, value)\n'),
)


def source():
    raw = BASE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA:
        raise ValueError("Frozen batched source changed")
    original = raw.decode()
    changed = original
    for before, after in SEAMS:
        if changed.count(before) != 1 or after in changed:
            raise ValueError("One exact single-contraction seam required")
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(SEAMS):
        inverse = inverse.replace(after, before, 1)
    if inverse != original:
        raise ValueError("Whole source inverse failed")
    ast.parse(changed)
    return changed


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError("Explicit single-BF16 attention admission required")
    module = ModuleType("single_batched_core")
    module.__package__ = __package__
    exec(compile(source(), str(__file__) + ":single_core", "exec"), module.__dict__)
    core = module.create(torch, enabled=True)
    core.candidate_arithmetic = "FP32 scores/P/dP/delta/dS and ordered KV accumulation; single BF16 P/dS contraction without residual"
    core.numerical_qualified = False
    return core
