"""Opt-in FP32 efficient-attention screens with the pinned large-SFT objective."""
import argparse
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_mfu25_run as parent
    from . import large_sft_mlp_replay_run as mlp
except ImportError:
    import large_sft_mfu25_run as parent
    import large_sft_mlp_replay_run as mlp

PROVIDERS = {'efficient':'large_sft_efficient_attention.py',
             'local_efficient':'large_sft_local_efficient_attention.py'}


def validate_plan(plan):
    parent.validate_plan({**plan,'forward_provider':'native_pack'})
    assert plan['forward_provider'] in PROVIDERS and not plan.get('profile')
    assert type(plan['mlp_replay']) is bool
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rank', action='store_true')
    args = parser.parse_args()
    plan = validate_plan(parent.base.read(args.plan))
    if args.rank:
        function = FunctionType(parent.rank_main.__code__,
            {**vars(parent), 'PROVIDERS':PROVIDERS,
             'make_run':mlp.make_run if plan['mlp_replay'] else parent.make_run}, 'rank_main')
        function(plan, args.output)
    else:
        controller = FunctionType(parent.base.controller.__code__,
            {**vars(parent.base), 'validate_plan':validate_plan, 'ENTRY':Path(__file__).resolve()}, 'controller')
        controller(args.plan.absolute(), args.output)


if __name__ == '__main__':
    main()
