"""Local dual forward and global query512 VJP; native global forward retained."""
try:
    from . import large_sft_joined_pack_attention as backward
    from . import large_sft_native_pack_forward as native
    from . import large_sft_dual_flash_forward as local
except ImportError:
    import large_sft_joined_pack_attention as backward
    import large_sft_native_pack_forward as native
    import large_sft_dual_flash_forward as local

LENGTHS = backward.LENGTHS


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit local-dual/global-query512 admission required')
    core = backward.create(torch, enabled=True)
    global_forward = native.create(torch, enabled=True)
    local_forward = local.create(torch, enabled=True)
    core.forward = lambda q,k,v,w: (global_forward.forward if w is None else local_forward.forward)(q,k,v,w)
    core.candidate_arithmetic = ('Local dual forward; native global forward; unchanged local query1024 VJP; '
                                'global joined-pack query512 VJP changes query accumulation grouping.')
    return core
