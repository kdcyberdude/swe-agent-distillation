"""Native Q/K/V reuse and saved-tail replay with the operation-qualified norms."""
import argparse
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_cached_tail as parent
    from . import large_sft_qkv_reuse as qkv
except ImportError:
    import large_sft_cached_tail as parent
    import large_sft_qkv_reuse as qkv


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['full_k_reuse'] is True
    return plan


def write_extension(output, rank, stats, tail_stats):
    assert stats['restored'] and stats['K_hits'] > 0 and stats['V_hits'] > 0 and not stats['missed_tiles']
    assert tail_stats['restored'] and tail_stats['saved_tail_entries'] == 15
    parent.parent.base.write(output / f'rank{rank}.native_reuse_extension.json', dict(
        qkv=stats, saved_group_tail=tail_stats, K_forward_M_geometry_changed=True,
        native_projection_arithmetic_identity_claimed=False,
        independent_native_projection_VJPs_unchanged=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rank', action='store_true')
    args = parser.parse_args()
    base = parent.parent.base
    plan = validate_plan(base.read(args.plan))
    if args.rank:
        function = FunctionType(parent.rank_main.__code__,
            {**vars(parent), 'qv': qkv, 'write_extension': write_extension}, 'rank_main')
        function(plan, args.output)
    else:
        function = FunctionType(base.controller.__code__,
            {**vars(base), 'validate_plan': validate_plan, 'ENTRY': Path(__file__).resolve()}, 'controller')
        function(args.plan.resolve(), args.output)


if __name__ == '__main__':
    main()
