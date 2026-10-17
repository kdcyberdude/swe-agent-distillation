"""Local dual-BF16 online forward; native-order global forward and pack256 VJP.

The constituent operation checks are reusable at unchanged source identities.
Their composition still requires a new full-model gradient/quality screen.
"""
try:
    from . import large_sft_native_pack_attention as native
    from . import large_sft_dual_flash_forward as local
except ImportError:
    import large_sft_native_pack_attention as native
    import large_sft_dual_flash_forward as local

LENGTHS = native.LENGTHS


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit local-dual/native-global admission required')
    core = native.create(torch, enabled=True)
    online = local.create(torch, enabled=True)
    native_forward = core.forward

    def forward(q, k, v, window):
        provider = online.forward if window == 1024 else native_forward
        return provider(q, k, v, window)

    core.forward = forward
    core.local_dual_forward_ledger = online.ledger
    core.candidate_arithmetic = (
        'Local-only dual-BF16 online forward; global native mm/softmax/order with '
        'fused probability pack; unchanged joined_pack256 VJP for both kinds.')
    return core
