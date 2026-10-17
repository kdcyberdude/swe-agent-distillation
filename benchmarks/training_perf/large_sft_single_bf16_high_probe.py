"""Reuse the fixed single-product token-frame proof for the slim P/dS backend."""
import argparse
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_single_bf16_token_probe as parent
    from . import large_sft_single_bf16_high_frame as candidate
except ImportError:
    import large_sft_single_bf16_token_probe as parent
    import large_sft_single_bf16_high_frame as candidate


run=FunctionType(parent.run.__code__,{**parent.run.__globals__,'candidate':candidate},'run')
validate_plan=parent.validate_plan


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run(validate_plan(parent.parent.json.loads(args.plan.read_text())),args.output)
