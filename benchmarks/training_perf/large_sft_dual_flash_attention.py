"""Unqualified dual-BF16 online forward with the query256 joined-pack VJP."""
try:
    from . import large_sft_dual_flash_forward as forward
    from . import large_sft_joined_pack256_attention as backward
except ImportError:
    import large_sft_dual_flash_forward as forward
    import large_sft_joined_pack256_attention as backward

LENGTHS = backward.LENGTHS


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit dual-flash attention admission required')
    core = backward.create(torch, enabled=True)
    online = forward.create(torch, enabled=True)

    def compute(q, k, v, window):
        result = online.forward(q, k, v, window)
        core.ledger['local_forward' if window is not None else 'global_forward'] += 1
        core.ledger['fused_forward_calls'] += 1
        return result

    core.forward = compute
    core.dual_forward_ledger = online.ledger
    core.candidate_arithmetic = (
        'BF16 represented QKV; FP32 online normalization and numerator with high/residual '
        'BF16 value contractions; BF16 output; unchanged joined_pack256 VJP. '
        'Fresh numerical, performance and training qualification required.')
    return core
