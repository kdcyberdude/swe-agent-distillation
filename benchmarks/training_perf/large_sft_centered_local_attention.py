"""Centered dual online local forward, native global forward and current VJPs."""
try:
    from . import large_sft_fused_local_vjp as native
    from . import large_sft_centered_dual_forward as local
except ImportError:
    import large_sft_fused_local_vjp as native
    import large_sft_centered_dual_forward as local

LENGTHS = native.LENGTHS


def create(torch,*,enabled=False):
    assert enabled is True
    core = native.create(torch,enabled=True)
    candidate = local.create(torch,enabled=True)
    original = core.forward
    core.forward = lambda q,k,v,window:(candidate.forward(q,k,v,window)
        if window == 1024 else original(q,k,v,window))
    core.candidate_arithmetic += '; local dual online forward centered in original logit units; global forward/current VJPs unchanged'
    return core
