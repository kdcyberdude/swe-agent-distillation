"""Native forward; separate cuBLAS MM contractions instead of batched dispatch.

The current BF16-to-FP32 BMM path selects many older CUTLASS75 kernels. Keep
every operand, probability and logical reduction, changing only GEMM dispatch.
CUDA accumulation order still requires the original numerical screens.
"""
from types import SimpleNamespace

try:
    from . import large_sft_native_pack_attention as parent
except ImportError:
    import large_sft_native_pack_attention as parent

LENGTHS = parent.LENGTHS


def separate_mm(torch, left, right, *, out_dtype):
    assert left.dtype == right.dtype == torch.bfloat16 and out_dtype == torch.float32
    assert left.ndim == right.ndim == 3 and left.shape[0] == right.shape[0]
    if left.shape[0] == 1:
        return torch.mm(left[0],right[0],out_dtype=out_dtype).unsqueeze(0)
    return torch.stack([torch.mm(a,b,out_dtype=out_dtype) for a,b in zip(left,right)])


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit MM attention-backward admission required')
    proxy = SimpleNamespace(**{**vars(torch),
        'bmm':lambda a,b,*,out_dtype:separate_mm(torch,a,b,out_dtype=out_dtype)})
    core = parent.create(proxy,enabled=True)
    forward = parent.create(torch,enabled=True)
    core.forward = forward.forward
    core.candidate_arithmetic = 'Unchanged native forward and logical VJP contractions; cuBLAS MM instead of BF16-to-FP32 BMM dispatch; no operand padding or precision change.'
    return core
