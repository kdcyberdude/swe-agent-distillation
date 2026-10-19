"""Bounded native-forward/fused-local-backward large SFT experiment."""
import argparse
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_mlp_vjp_run as parent
except ImportError:
    import large_sft_mlp_vjp_run as parent


def validate_plan(plan):
    parent.validate_plan({**plan,'forward_provider':'native_pack'})
    assert plan['forward_provider'] == 'fused_local_vjp'
    return plan


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--rank',action='store_true')
    args=parser.parse_args()
    base=parent.parent.parent.base
    plan=validate_plan(base.read(args.plan))
    if args.rank:
        original=parent.parent.parent
        function=FunctionType(original.rank_main.__code__,{**vars(original),
            'make_run':parent.make_run,'PROVIDERS':{'fused_local_vjp':'large_sft_fused_local_vjp.py'}},'rank_main')
        function(plan,args.output)
    else:
        function=FunctionType(base.controller.__code__,{**vars(base),
            'validate_plan':validate_plan,'ENTRY':Path(__file__).resolve()},'controller')
        function(args.plan.absolute(),args.output)


if __name__ == '__main__':
    main()
