"""Native forward with an explicitly scoped cuBLASLt attention VJP.

All inputs, masks, contractions and precision flags stay fixed. Backend choice
is restored on success and failure; native forward/other model operations use
their original backend. New CUDA numerical and performance evidence is needed.
"""
try:
    from . import large_sft_native_pack_attention as parent
except ImportError:
    import large_sft_native_pack_attention as parent

LENGTHS = parent.LENGTHS


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit cuBLASLt attention-VJP admission required')
    core = parent.create(torch,enabled=True)
    original_vjp = core.vjp
    def vjp(*args):
        select = torch.backends.cuda.preferred_blas_library
        original = select()
        try:
            select('cublaslt')
            return original_vjp(*args)
        finally:
            select(original)
            assert select() == original
    core.vjp = vjp
    core.candidate_arithmetic = 'Native forward; same BF16-input/FP32-output VJP contractions with scoped cuBLASLt selection; all reduction/TF32 flags preserved.'
    return core
