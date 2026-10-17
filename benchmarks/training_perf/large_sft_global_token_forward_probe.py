"""Full original native bytes and bounded frame timing without duplicate P pack.

The original native high/residual are reused, and the unused debug FP32 P
allocation is disabled only in incremental forward. All actual/dense full
DQ/DK/DV/statistics gates remain. Measure whole frame calls, not a pack-only
microbenchmark. No model, MFU or training-quality admission.
"""
import argparse
import inspect
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_global_token_stream_probe as parent
    from . import large_sft_global_token_forward as forward
    from . import large_sft_token_attention_profile as timing
except ImportError:
    import large_sft_global_token_stream_probe as parent
    import large_sft_global_token_forward as forward
    import large_sft_token_attention_profile as timing

base=parent.base


def source():
    original=inspect.getsource(parent.operations)
    seams=[('high,low,p,statistics=exporter.pack(logits,start,length,True)',
        'high,low,p,statistics=exporter.pack(logits,start,length,False)'),
        ('forward_step=stream.compile_step(current.backward.source(),',
         'forward_step=stream.compile_step(_forward.source(),')]
    changed=original
    for before,after in seams:
        assert changed.count(before)==1
        changed=changed.replace(before,after)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before)
    assert inverse==original
    return changed


def run(plan,output):
    namespace={**vars(parent),'_forward':forward}
    exec(compile(source(),__file__+':forward_only_inverse','exec'),namespace)
    operation=namespace['operations']
    # The timing wrapper copies operation globals from its parent. Preserve
    # every actual global in the source-generated operation explicitly.
    probe=SimpleNamespace(**{**vars(parent),'_forward':forward,'operations':operation})
    runner=FunctionType(timing.run.__code__,{**vars(timing),'global_probe':probe},'run')
    return runner(plan,output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
