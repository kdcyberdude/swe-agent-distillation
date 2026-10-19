"""Native local Q/V reuse and saved-tail replay on the qualified norm candidate."""
import argparse
import inspect
from pathlib import Path
from types import FunctionType, SimpleNamespace

try:
    from . import large_sft_optimized as parent
    from . import large_sft_qv_reuse as qv
    from . import large_sft_tail_checkpoint as tail
except ImportError:
    import large_sft_optimized as parent
    import large_sft_qv_reuse as qv
    import large_sft_tail_checkpoint as tail

QV_BEFORE = parent.REUSE_AFTER
QV_AFTER = QV_BEFORE.replace('with _projection_reuse', 'with _qv_reuse(policy, native, enabled=True) as _qv_stats, _projection_reuse')
TAIL_BEFORE = '                with scheduler.scope(policy,torch,grouped_forward,state.function,runtime.transport,runtime.weights,enabled=True) as checkpoint:\n'
TAIL_AFTER = TAIL_BEFORE.replace('with scheduler.scope', 'with _tail_checkpoint(policy, runtime.weights, enabled=True) as _tail_stats, scheduler.scope')
EXPORT_BEFORE = '        _write_optimization(output, rank, plan, _reuse_stats)\n'
EXPORT_AFTER = EXPORT_BEFORE + '        _write_extension(output, rank, _qv_stats, _tail_stats)\n'


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['optimization'] == 'mlp_reuse_norm_vjp'
    assert plan['local_qv_reuse'] is True and plan['saved_group_tail'] is True
    return plan


def render_factory(source, fused_norm):
    source, seams = parent.render_factory(source, fused_norm)
    seams += [(QV_BEFORE, QV_AFTER, 1), (TAIL_BEFORE, TAIL_AFTER, 1),
              (EXPORT_BEFORE, EXPORT_AFTER, 1),
              ('        grouped_forward = grouped_namespace[\'forward\']\n',
               '        grouped_forward = _saved_tail_forward(grouped_namespace[\'forward\'])\n', 1)]
    before = '                _write_optimization=_write_optimization)\n'
    after = ('                _write_optimization=_write_optimization, _qv_reuse=_qv_reuse,\n'
             '                _tail_checkpoint=_tail_checkpoint, _write_extension=_write_extension,\n'
             '                _saved_tail_forward=_saved_tail_forward)\n')
    assert source.count(before) == 1
    return source.replace(before, after, 1), seams


def write_extension(output, rank, qv_stats, tail_stats):
    assert qv_stats['restored'] and qv_stats['hits'] > 0 and not qv_stats['missed_tiles']
    assert tail_stats['restored'] and tail_stats['saved_tail_entries'] == 15
    parent.base.write(output / f'rank{rank}.native_reuse_extension.json', dict(
        local_qv=qv_stats, saved_group_tail=tail_stats, native_projection_arithmetic_changed=False,
        independent_native_projection_VJPs_unchanged=True))


def rank_main(plan, output):
    proxy = SimpleNamespace(**{**vars(parent.base), '_qv_reuse': qv.binding,
        '_tail_checkpoint': tail.binding, '_write_extension': write_extension,
        '_saved_tail_forward': tail.grouped_forward})
    function = FunctionType(parent.rank_main.__code__,
        {**parent.__dict__, 'base': proxy, 'render_factory': render_factory}, 'rank_main')
    function(plan, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rank', action='store_true')
    args = parser.parse_args()
    plan = validate_plan(parent.base.read(args.plan))
    if args.rank:
        rank_main(plan, args.output)
    else:
        function = FunctionType(parent.base.controller.__code__,
            {**vars(parent.base), 'validate_plan': validate_plan, 'ENTRY': Path(__file__).resolve()}, 'controller')
        function(args.plan.resolve(), args.output)


if __name__ == '__main__':
    main()
