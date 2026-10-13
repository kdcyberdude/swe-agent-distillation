"""Optional fused forward and scaled-FP16 ideal-attention contractions.

FP32 scores/probabilities/dP/delta/dS and ordered KV sums are preserved. Only
P/dS contractions use a single scaled FP16 bmm with FP32 output. This changes
arithmetic and is unqualified. No framework/CUDA access occurs at import.
"""
import ast
import hashlib
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace

try:
    from . import large_sft_attention as fused
    from . import large_sft_batched_attention as lifecycle
except ImportError:
    import large_sft_attention as fused
    import large_sft_batched_attention as lifecycle

HERE = Path(__file__).resolve().parent
BASE = HERE / 'large_sft_batched_attention.py'
BASE_SHA = 'c95e96a725721a4060027bbcff35c1d9f1437ec89435e5440e3b581eba01778d'
LENGTHS = lifecycle.LENGTHS
SEAMS = (
    ('tile = 256 if window is None else 1024', 'tile = 512 if window is None else 1024'),
    ('batch_size = 2 if window is None else 4', 'batch_size = 1 if window is None else 4'),
    ('        high = value.to(torch.bfloat16)\n        low = (value - high.float()).to(torch.bfloat16)',
     '        high = value\n        low = high  # Unused alias; contraction scales the FP32 value.'),
    ('        return mm(high, value) + mm(low, value)',
     '''        result = _scaled_product(torch, high, value)
        count(phase + "_mm")
        count("FP32_output_mm")
        count("FP16_input_mm")
        return result'''),
)


def scaled_operand(torch, value):
    """Normalize max magnitude into [1,2), including a zero-safe device path."""
    represented = value.float()
    maximum = represented.abs().amax()
    _, exponent = torch.frexp(maximum)
    shift = torch.where(maximum == 0, torch.zeros_like(exponent), 1-exponent)
    return torch.ldexp(represented, shift).to(torch.float16), shift


def scaled_product(torch, left, right):
    a, ashift = scaled_operand(torch, left)
    b, bshift = scaled_operand(torch, right)
    # CPU emulates accumulation on exactly the represented FP16 operands.
    result = (torch.bmm(a.float(), b.float()) if a.device.type == 'cpu'
              else torch.bmm(a, b, out_dtype=torch.float32))
    return torch.ldexp(result, -ashift-bshift)


def source():
    raw = BASE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA:
        raise ValueError('Frozen batched source changed')
    original = raw.decode(); changed = original
    for before, after in SEAMS:
        if changed.count(before) != 1 or after in changed:
            raise ValueError('One exact scaled-FP16 seam required')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(SEAMS):
        inverse = inverse.replace(after, before, 1)
    if inverse != original:
        raise ValueError('Whole source inverse failed')
    ast.parse(changed)
    return changed


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit scaled-FP16 attention admission required')
    module = ModuleType('scaled_fp16_attention_core'); module.__package__ = __package__
    module.__dict__['_scaled_product'] = scaled_product
    exec(compile(source(), str(__file__)+':fp16_core', 'exec'), module.__dict__)
    backward = module.create(torch, enabled=True)
    backward.ledger['FP16_input_mm'] = 0
    forward = fused.create(torch, enabled=True)
    ledger = backward.ledger
    ledger.update(local_forward=0, global_forward=0, fused_forward_calls=0)
    def forward_call(q, k, v, window):
        with lifecycle._empty_fill(torch, forward.flags):
            result = forward.forward(q, k, v, window)
        ledger['local_forward' if window is not None else 'global_forward'] += 1
        ledger['fused_forward_calls'] = forward.ledger['fused_forward_calls']
        return result
    return SimpleNamespace(forward=forward_call, vjp=backward.vjp,
        validate=backward.validate, flags=backward.flags, ledger=ledger,
        packing_ledger=backward.packing_ledger, fused_ledger=forward.fused_ledger,
        common_forward_changed=True, numerical_qualified=False,
        training_integration_ready=False, replicas=1,
        candidate_arithmetic='Fused forward; independent FP32 P/dP/delta/dS and KV sums; scaled FP16 contraction operands with FP32 bmm output; global512/batch1 local1024/batch4')
