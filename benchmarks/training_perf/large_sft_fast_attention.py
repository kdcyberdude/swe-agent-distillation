"""Provisional fused forward with single-BF16 ideal-attention contractions.

Backward independently recomputes FP32 P/dP/delta/dS. It receives no saved
fused output. Omitting the residual contraction requires fresh qualification.
No framework or CUDA access occurs at import.
"""
from types import SimpleNamespace

try:
    from . import large_sft_attention as fused
    from . import large_sft_single_attention as single
    from . import large_sft_batched_attention as lifecycle
except ImportError:
    import large_sft_attention as fused
    import large_sft_single_attention as single
    import large_sft_batched_attention as lifecycle

LENGTHS = single.LENGTHS


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError("Explicit fast attention admission required")
    forward_provider = fused.create(torch, enabled=True)
    backward_provider = single.create(torch, enabled=True)
    ledger = backward_provider.ledger
    ledger.update(local_forward=0, global_forward=0, fused_forward_calls=0)

    def forward(q, k, v, window):
        with lifecycle._empty_fill(torch, forward_provider.flags):
            result = forward_provider.forward(q, k, v, window)
        ledger["local_forward" if window is not None else "global_forward"] += 1
        ledger["fused_forward_calls"] = forward_provider.ledger["fused_forward_calls"]
        return result

    return SimpleNamespace(forward=forward, vjp=backward_provider.vjp,
        validate=backward_provider.validate, flags=backward_provider.flags,
        ledger=ledger, packing_ledger=backward_provider.packing_ledger,
        fused_ledger=forward_provider.fused_ledger,
        common_forward_changed=True, numerical_qualified=False,
        training_integration_ready=False, replicas=1,
        candidate_arithmetic="Fused local/global forward; independent FP32 P/dP/delta/dS and ordered KV sums, single BF16 P/dS contraction without residual; not rounded-forward derivative")
