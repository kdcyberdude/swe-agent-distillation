"""FP32 efficient local attention; retained native-pack global attention."""
try:
    from . import large_sft_efficient_attention as local
    from . import large_sft_native_pack_attention as native
except ImportError:
    import large_sft_efficient_attention as local
    import large_sft_native_pack_attention as native

LENGTHS = native.LENGTHS


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit local efficient-attention admission required')
    core = native.create(torch, enabled=True)
    efficient = local.create(torch, enabled=True)
    original_forward, original_vjp = core.forward, core.vjp
    core.forward = lambda q,k,v,w: (efficient.forward if w is not None else original_forward)(q,k,v,w)
    core.vjp = lambda q,k,v,g,w: (efficient.vjp if w is not None else original_vjp)(q,k,v,g,w)
    core.local_efficient_ledger = efficient.ledger
    core.candidate_arithmetic = 'FP32 efficient local forward/VJP; unchanged native-pack global forward/VJP.'
    return core
