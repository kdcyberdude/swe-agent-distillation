"""Q/K/V and checkpoint reuse with native Torch norm reductions retained."""
import argparse
from pathlib import Path
from types import FunctionType, SimpleNamespace

try:
    from . import large_sft_qkv_global as parent
    from . import large_sft_rmsnorm_native_reductions as norms
except ImportError:
    import large_sft_qkv_global as parent
    import large_sft_rmsnorm_native_reductions as norms


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['norm_native_reductions'] is True
    return plan


def rank_main(plan, output):
    helper = parent.parent.parent
    optimized = SimpleNamespace(**{**vars(helper.parent), 'norms': norms})
    function = FunctionType(helper.rank_main.__code__,
        {**vars(helper), 'parent': optimized, 'qv': parent.parent.qkv,
         'tail': parent.saved, 'write_extension': parent.write_extension}, 'rank_main')
    function(plan, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rank', action='store_true')
    args = parser.parse_args()
    base = parent.parent.parent.parent.base
    plan = validate_plan(base.read(args.plan))
    if args.rank:
        rank_main(plan, args.output)
    else:
        function = FunctionType(base.controller.__code__,
            {**vars(base), 'validate_plan': validate_plan, 'ENTRY': Path(__file__).resolve()}, 'controller')
        function(args.plan.resolve(), args.output)


if __name__ == '__main__':
    main()
