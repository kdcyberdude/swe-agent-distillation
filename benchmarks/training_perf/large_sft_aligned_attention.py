"""Native-byte forward with aligned BF16 batched backward contractions.

Local2047-key planes force older alignment-one GEMM kernels in the profile.
Private zero padding and contiguous operands admit aligned kernels; requested
outputs, probabilities, masks, useful-work accounting and BF16 inputs stay fixed.
Backward reduction order may change and requires fresh oracle qualification.
"""
from types import SimpleNamespace

try:
    from . import large_sft_native_pack_attention as parent
except ImportError:
    import large_sft_native_pack_attention as parent

LENGTHS = parent.LENGTHS


def aligned_bmm(torch, left, right, *, out_dtype):
    assert left.dtype == right.dtype == torch.bfloat16 and out_dtype == torch.float32
    inner_padding = (-left.shape[-1]) % 8
    output_padding = (-right.shape[-1]) % 8
    if inner_padding:
        left = torch.nn.functional.pad(left,(0,inner_padding))
    else:
        left = left.contiguous()
    if inner_padding or output_padding:
        right = torch.nn.functional.pad(right,(0,output_padding,0,inner_padding))
    else:
        right = right.contiguous()
    result = torch.bmm(left,right,out_dtype=out_dtype)
    return result[..., :-output_padding] if output_padding else result


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit aligned attention-backward admission required')
    ledger = dict(calls=0,inner_padding_calls=0,output_padding_calls=0)
    def bmm(left,right,*,out_dtype):
        ledger['calls'] += 1
        ledger['inner_padding_calls'] += int(left.shape[-1]%8 != 0)
        ledger['output_padding_calls'] += int(right.shape[-1]%8 != 0)
        return aligned_bmm(torch,left,right,out_dtype=out_dtype)
    proxy = SimpleNamespace(**{**vars(torch),'bmm':bmm})
    core = parent.create(proxy,enabled=True)
    # Forward uses the real Torch module and exactly the unchanged native mm/
    # softmax/probability packing program. The proxy is confined to the VJP.
    forward = parent.create(torch,enabled=True)
    core.forward = forward.forward
    core.aligned_bmm_ledger = ledger
    core.candidate_arithmetic = 'Unchanged native forward; zero-padded contiguous BF16 BMM VJP with FP32 output, original masks/probability packing/GQA grouping.'
    return core
