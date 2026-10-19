"""Native forward, fused local VJP and retained joined-pack global query512 VJP."""
try:
    from . import large_sft_fused_local_vjp as local
    from . import large_sft_joined_pack_attention as global_attention
except ImportError:
    import large_sft_fused_local_vjp as local
    import large_sft_joined_pack_attention as global_attention

LENGTHS=local.LENGTHS


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit fused-local/global-query512 admission required')
    core=local.create(torch,enabled=True)
    global_core=global_attention.create(torch,enabled=True)
    local_vjp=core.vjp
    core.vjp=lambda q,k,v,g,w:(global_core.vjp if w is None else local_vjp)(q,k,v,g,w)
    core.candidate_arithmetic='Native forward; qualified three-pass local VJP; joined-pack global query512 VJP changes query accumulation grouping.'
    return core
