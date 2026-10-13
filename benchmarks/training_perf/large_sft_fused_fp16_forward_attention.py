"""FP16 fused forward on represented BF16 inputs; unchanged joined-pack VJP.

The extra FP16 exponent rounding is intentional and requires fresh numerical
and training qualification. Only forward temporaries use FP16; the model and
returned activations retain BF16. No CUDA work occurs at import.
"""
try:
    from . import large_sft_attention as fused
    from . import large_sft_joined_pack_attention as backward
    from .large_sft_batched_attention import _empty_fill
except ImportError:
    import large_sft_attention as fused
    import large_sft_joined_pack_attention as backward
    from large_sft_batched_attention import _empty_fill

LENGTHS = backward.LENGTHS


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit FP16-forward admission required')
    core = backward.create(torch, enabled=True)

    def forward(q, k, v, window):
        length, dimension, groups = core.validate(q, k, v, window=window)
        with _empty_fill(torch, core.flags), torch.no_grad():
            if window is not None:
                qh, kh, vh = (t.to(torch.float16) for t in (q, k, v))
                temporary = fused._flash(torch, qh, kh, vh)
                del qh, kh, vh
                result = temporary.to(torch.bfloat16)
                count = 1
            else:
                result = torch.empty((1, length, 32, dimension), device=q.device, dtype=q.dtype)
                for head in range(4):
                    first, last = head * groups, (head + 1) * groups
                    qh, kh, vh = (t.to(torch.float16) for t in
                        (q[:, first:last], k[:, head:head+1], v[:, head:head+1]))
                    temporary = fused._efficient(torch, qh, kh, vh)
                    result[:, :, first:last].copy_(temporary)
                    del qh, kh, vh, temporary
                count = 4
        core.ledger['local_forward' if window is not None else 'global_forward'] += 1
        core.ledger['fused_forward_calls'] += count
        return result

    core.forward = forward
    core.candidate_arithmetic = (
        'BF16 represented QKV converted to FP16 for fused forward, BF16 returned Y; '
        'unchanged joined_pack dual-BF16/FP32 VJP; FP16 input exponent rounding '
        'and probability precision require independent qualification')
    return core
