"""Native Q/K/V reuse with one saved global-preferred layer per group."""
import argparse
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_qkv_tail as parent
    from . import large_sft_saved_global as saved
except ImportError:
    import large_sft_qkv_tail as parent
    import large_sft_saved_global as saved


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['saved_layer_selection'] == 'global_preferred'
    return plan


def write_extension(output, rank, stats, saved_stats):
    assert stats['restored'] and stats['K_hits'] > 0 and stats['V_hits'] > 0 and not stats['missed_tiles']
    assert saved_stats['restored'] and saved_stats['saved_tail_entries'] == 15
    parent.parent.parent.base.write(output / f'rank{rank}.native_reuse_extension.json', dict(
        qkv=stats, saved_group_layer=saved_stats, K_forward_M_geometry_changed=True,
        native_projection_arithmetic_identity_claimed=False,
        independent_native_projection_VJPs_unchanged=True))


def rank_main(plan, output):
    helper = parent.parent
    function = FunctionType(helper.rank_main.__code__,
        {**vars(helper), 'qv': parent.qkv, 'tail': saved, 'write_extension': write_extension}, 'rank_main')
    function(plan, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rank', action='store_true')
    args = parser.parse_args()
    base = parent.parent.parent.base
    plan = validate_plan(base.read(args.plan))
    if args.rank:
        rank_main(plan, args.output)
    else:
        function = FunctionType(base.controller.__code__,
            {**vars(base), 'validate_plan': validate_plan, 'ENTRY': Path(__file__).resolve()}, 'controller')
        function(args.plan.resolve(), args.output)


if __name__ == '__main__':
    main()
