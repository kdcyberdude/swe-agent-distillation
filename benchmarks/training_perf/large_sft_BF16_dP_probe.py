"""Numerical feasibility only for a BF16 global-attention dP buffer.

Run the real BF16-output GEMM on retained layer59 operands, then widen its
output for the unchanged native P/dS kernel. This deliberately earns no timing
or model admission: a fixed FP64 failure avoids building a narrower kernel.
"""
import argparse
from pathlib import Path

try:
    from . import large_sft_reciprocal_PDS_probe as parent
except ImportError:
    import large_sft_reciprocal_PDS_probe as parent

base=parent.base
SEAMS=(
    ("    backend = candidate.bind(torch,plan['build_directory'])\n",
     "    backend = _current.bind(torch,plan['control_build_directory'])\n"),
    ('        ph,pl,p = native.pack(logits,start,length,True)\n',
     '        dp_BF16 = torch.bmm(go,v[0,head,:end].T.unsqueeze(0)).reshape(8,length,end)\n'
     '        assert dp_BF16.dtype==torch.bfloat16\n'
     '        widened_dp = dp_BF16.float()\n'
     '        ph,pl,p = native.pack(logits,start,length,True)\n'),
    ('        proposed_delta,*proposed = backend.fused(logits,dp,statistics,start,length,True)\n',
     '        proposed_delta,*proposed = backend.fused(logits,widened_dp,statistics,start,length,True)\n'),
    ("            comparisons_FP64=checks,passed=passed,native_byte_comparisons_diagnostic_only=True,\n",
     "            comparisons_FP64=checks,passed=passed,native_byte_comparisons_diagnostic_only=True,\n"
     "            BF16_dP_words_equal_to_rounded_native=equal(dp_BF16,dp.to(torch.bfloat16)),\n"
     "            narrow_dP_buffer_bytes=dp_BF16.numel()*dp_BF16.element_size(),\n"
     "            widened_input_for_numerical_screen_only=True,\n"),
    ("schema='large_sft_reciprocal_high_PDS_screen_v1'",
     "schema='large_sft_BF16_dP_feasibility_v1'"),
)


def source():
    original=parent.source()
    first=original.index('        def control():\n')
    last=original.index('    report.update(complete=True,passed=True)',first)
    timing=original[first:last]
    changed=original[:first]+'        del logits,go,dp,statistics,dp_BF16,widened_dp\n'+original[last:]
    for before,after in SEAMS:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    restored=changed
    for before,after in reversed(SEAMS):restored=restored.replace(after,before,1)
    restored=restored.replace('        del logits,go,dp,statistics,dp_BF16,widened_dp\n',timing,1)
    assert restored==original,'Original34-case references, tolerances and causal/zero checks retained'
    return changed


_scope={**parent._scope,'__doc__':__doc__}
exec(compile(source(),__file__+':unchanged_kernel_narrow_GEMM_numerical_screen','exec'),_scope)
run=_scope['run']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
