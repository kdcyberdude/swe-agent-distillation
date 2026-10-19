"""Original bounded operation gate with weight-LHS MMA operand placement.

Same retained inputs, BF16 weight-word proof, FP64/zero checks, current
decode-plus-VJP controls, quotas and stop rule. Only the candidate dot layout
changes; no model admission or MFU credit follows from this operation screen.
"""
import argparse
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_packed_BF16_vjp_probe as parent
    from . import large_sft_weight_lhs_vjp as candidate
except ImportError:
    import large_sft_packed_BF16_vjp_probe as parent
    import large_sft_weight_lhs_vjp as candidate

base=parent.base
validate_plan=parent.validate_plan
assert candidate._weight_tile is parent.candidate._weight_tile
run=FunctionType(parent.run.__code__,{**parent.run.__globals__,'candidate':candidate,'__doc__':__doc__},'run')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
