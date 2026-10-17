"""Native-order packed forward with the unchanged joined-pack query256 VJP."""
try:
    from . import large_sft_native_pack_forward as forward
    from . import large_sft_joined_pack256_attention as backward
except ImportError:
    import large_sft_native_pack_forward as forward
    import large_sft_joined_pack256_attention as backward

LENGTHS=backward.LENGTHS


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit native-pack attention admission required')
    core=backward.create(torch,enabled=True)
    native=forward.create(torch,enabled=True)
    core.forward=native.forward
    core.native_forward_ledger=native.ledger
    core.candidate_arithmetic='Native matmul and softmax forward with separate-rounding fused probability pack and in-place private-logit mask; unchanged joined_pack256 VJP'
    return core
