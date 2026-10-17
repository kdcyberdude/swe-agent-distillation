"""Centered dual online global forward with current local/global VJPs."""
try:
    from . import large_sft_fused_local_vjp as native
    from . import large_sft_centered_dual_forward as online
except ImportError:
    import large_sft_fused_local_vjp as native
    import large_sft_centered_dual_forward as online

LENGTHS = native.LENGTHS


def create(torch,*,enabled=False):
    assert enabled is True
    core = native.create(torch,enabled=True)
    candidate = online.create(torch,enabled=True)
    original = core.forward
    core.forward = lambda q,k,v,window:(candidate.forward(q,k,v,window)
        if window is None else original(q,k,v,window))
    core.candidate_arithmetic += '; global dual online forward centered in original logit units; local forward/all VJPs unchanged'
    return core
