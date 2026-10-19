"""Global-only FP16 fused forward, native local forward and qualified VJPs.

Temporary global operands/probabilities useFP16; model/output interfaces stay
BF16. This arithmetic experiment needs independent forward and training gates.
"""
try:
    from . import large_sft_fused_local_vjp as parent
    from . import large_sft_fused_fp16_forward_attention as fused
except ImportError:
    import large_sft_fused_local_vjp as parent
    import large_sft_fused_fp16_forward_attention as fused

LENGTHS=parent.LENGTHS


def create(torch,*,enabled=False):
    if enabled is not True:raise ValueError('Explicit global-only FP16-forward admission required')
    core=parent.create(torch,enabled=True);candidate=fused.create(torch,enabled=True)
    original=core.forward
    core.forward=lambda q,k,v,w:(candidate.forward if w is None else original)(q,k,v,w)
    core.candidate_arithmetic='Global-only FP16 fused forward over representedBF16 operands; native localforward; qualified localVJP/nativepack256globalVJP unchanged. FP16 exponent/probability rounding requires independent qualification.'
    return core
