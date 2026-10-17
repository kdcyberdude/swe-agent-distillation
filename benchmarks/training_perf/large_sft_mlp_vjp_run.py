"""Original frozen MLP input VJP with unused reconstruction outputs omitted."""
import argparse
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_mlp_replay_run as parent
    from . import large_sft_mlp_vjp_replay as replay
except ImportError:
    import large_sft_mlp_replay_run as parent
    import large_sft_mlp_vjp_replay as replay


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['mlp_down_vjp_only'] is True
    return plan


def make_run(*args):
    function = FunctionType(parent.make_run.__code__,
        {**vars(parent),'replay':replay},'make_run')
    return function(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rank', action='store_true')
    args = parser.parse_args()
    base = parent.parent.base
    plan = validate_plan(base.read(args.plan))
    if args.rank:
        function = FunctionType(parent.parent.rank_main.__code__,
            {**vars(parent.parent),'make_run':make_run},'rank_main')
        function(plan,args.output)
    else:
        function = FunctionType(base.controller.__code__,
            {**vars(base),'validate_plan':validate_plan,'ENTRY':Path(__file__).resolve()},'controller')
        function(args.plan.absolute(),args.output)


if __name__ == '__main__':
    main()
