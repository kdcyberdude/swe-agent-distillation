"""Provisional fused forward with independently recomputed native-style VJP.

Flash local/ATen efficient global forward; batched dual-BF16, FP32-accumulating
ideal-attention backward. This is not differentiation of the rounded fused
forward program, consistent with the existing ideal-attention VJP contract.
No framework or CUDA access occurs at import.
"""
from types import SimpleNamespace

try:
    from . import large_sft_attention as fused
    from . import large_sft_batched_attention as accurate
except ImportError:
    import large_sft_attention as fused
    import large_sft_batched_attention as accurate

LENGTHS = accurate.LENGTHS


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError("Explicit hybrid attention admission required")
    forward_provider = fused.create(torch, enabled=True)
    backward_provider = accurate.create(torch, enabled=True)
    ledger = backward_provider.ledger
    ledger.update(local_forward=0, global_forward=0, fused_forward_calls=0)

    def forward(q, k, v, window):
        with accurate._empty_fill(torch, forward_provider.flags):
            result = forward_provider.forward(q, k, v, window)
        key = "local_forward" if window is not None else "global_forward"
        ledger[key] += 1
        ledger["fused_forward_calls"] = forward_provider.ledger["fused_forward_calls"]
        return result

    return SimpleNamespace(forward=forward, vjp=backward_provider.vjp,
        validate=backward_provider.validate, flags=backward_provider.flags,
        ledger=ledger, packing_ledger=backward_provider.packing_ledger,
        fused_ledger=forward_provider.fused_ledger,
        common_forward_changed=True, numerical_qualified=False,
        training_integration_ready=False, replicas=1,
        candidate_arithmetic="Fused forward; independently recomputed dual-BF16/FP32 ideal-attention VJP; not derivative of rounded forward")
