"""Source-pinned MLP replay screen on the existing QKV/global SFT worker."""
import argparse
from pathlib import Path
from types import FunctionType, SimpleNamespace

try:
    from . import large_sft_mfu25_run as parent
    from . import large_sft_mlp_replay as replay
except ImportError:
    import large_sft_mfu25_run as parent
    import large_sft_mlp_replay as replay


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['mlp_replay'] is True and not plan.get('profile')
    return plan


def render_factory(source, profile=False):
    assert not profile
    source, seams = parent.render_factory(source, False)
    before = parent.cached.TAIL_AFTER
    after = before.replace('as _tail_stats, scheduler.scope',
        'as _tail_stats, _mlp_replay(policy, torch, runtime.weights, enabled=True) as _mlp_stats, scheduler.scope')
    seams += [(before, after, 1),
        ("        export_training_state(selected,parameter_names,optimizer,output,rank,gather_adapters=False)\n",
         "        _write_mlp_replay(output, rank, _mlp_stats)\n        export_training_state(selected,parameter_names,optimizer,output,rank,gather_adapters=False)\n", 1)]
    before = '                _saved_tail_forward=_saved_tail_forward)\n'
    after = '                _saved_tail_forward=_saved_tail_forward, _mlp_replay=_mlp_replay, _write_mlp_replay=_write_mlp_replay)\n'
    assert source.count(before) == 1
    return source.replace(before, after, 1), seams


def write_stats(output, rank, stats):
    assert stats['restored'] and stats['replay_hits'] == stats['native_input_checks']
    assert stats['replay_hits'] > 0
    parent.base.write(output / f'rank{rank}.mlp-replay.json', stats)


def make_run(*args):
    base = SimpleNamespace(**{**vars(parent.base), '_mlp_replay':replay.binding,
                              '_write_mlp_replay':write_stats})
    function = FunctionType(parent.make_run.__code__,
        {**vars(parent), 'base':base, 'render_factory':render_factory}, 'make_run', parent.make_run.__defaults__)
    return function(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rank', action='store_true')
    args = parser.parse_args()
    plan = validate_plan(parent.base.read(args.plan))
    if args.rank:
        function = FunctionType(parent.rank_main.__code__,
            {**vars(parent), 'make_run':make_run}, 'rank_main')
        function(plan, args.output)
    else:
        controller = FunctionType(parent.base.controller.__code__,
            {**vars(parent.base), 'validate_plan':validate_plan, 'ENTRY':Path(__file__).resolve()}, 'controller')
        controller(args.plan.absolute(), args.output)


if __name__ == '__main__':
    main()
