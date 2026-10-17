"""Fixed FP64/full-byte proof of natural-token attention on padded head strides."""
import argparse
from pathlib import Path

try:
    from . import large_sft_single_bf16_token_probe as parent
    from . import large_sft_padded_global_frame as candidate
except ImportError:
    import large_sft_single_bf16_token_probe as parent
    import large_sft_padded_global_frame as candidate


def source():
    original=parent.source()
    before="schema='large_sft_single_bf16_token_frame_v1'"
    after="schema='large_sft_padded_head_global_token_frame_v1'"
    assert original.count(before)==1
    changed=original.replace(before,after,1)
    assert changed.replace(after,before,1)==original
    return changed


_scope={**parent.run.__globals__,'candidate':candidate}
exec(compile(source(),__file__+':padded_stride_original_gates','exec'),_scope)
run=_scope['run'];validate_plan=parent.validate_plan


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(validate_plan(parent.parent.json.loads(args.plan.read_text())),args.output)
