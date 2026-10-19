"""Opt-in large SFT worker for qualified native reuse and norm VJP experiments."""
import argparse
import ast
import inspect
import os
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_run as base
    from . import large_sft_projection_reuse as reuse
    from . import large_sft_rmsnorm as norms
except ImportError:
    import large_sft_run as base
    import large_sft_projection_reuse as reuse
    import large_sft_rmsnorm as norms

REUSE_BEFORE = "        with unused_kv.binding(policy, enabled=True), norm_storage.binding(policy, torch, original_norm, enabled=True), \\\n"
REUSE_AFTER = "        with _projection_reuse(policy, native, enabled=True) as _reuse_stats, unused_kv.binding(policy, enabled=True), norm_storage.binding(policy, torch, original_norm, enabled=True), \\\n"
NORM_BEFORE = "        norm_storage = load(HERE / 'grpo-fullcycle-root-default-20261011-norm-retirement-v1.py', 'native_norm_storage')\n"
NORM_AFTER = "        norm_storage = _optimized_norm_storage\n"


def validate_plan(plan):
    base.validate_plan(plan)
    assert plan['attention'] == 'native_pack'
    assert plan['optimization'] in ('mlp_reuse', 'mlp_reuse_norm_vjp')
    return plan


def render_factory(source, fused_norm):
    seams = [(REUSE_BEFORE, REUSE_AFTER, 1),
             ("        export_training_state(selected,parameter_names,optimizer,output,rank,gather_adapters=False)\n",
              "        _write_optimization(output, rank, plan, _reuse_stats)\n        export_training_state(selected,parameter_names,optimizer,output,rank,gather_adapters=False)\n", 1)]
    if fused_norm:
        seams.append((NORM_BEFORE, NORM_AFTER, 1))
    before = '            edits = edits + extra\n'
    after = '            edits = edits + extra + _optimization_seams\n'
    assert source.count(before) == 1 and after not in source
    source = source.replace(before, after, 1)
    before = '                _capture_local_gradients=capture_local_gradients)\n'
    after = ('                _capture_local_gradients=capture_local_gradients,\n'
             '                _projection_reuse=_projection_reuse, _optimized_norm_storage=_optimized_norm_storage,\n'
             '                _write_optimization=_write_optimization)\n')
    assert source.count(before) == 1 and after not in source
    source = source.replace(before, after, 1)
    ast.parse(source)
    return source, seams


def write_optimization(output, rank, plan, stats):
    assert stats['MLP_methods_restored'] and stats['reuse']['methods_restored']
    assert stats['reuse']['retained_cache_empty_after_close']
    assert stats['reuse']['sibling_hits'] > 0
    base.write(output / f'rank{rank}.optimization.json', dict(
        optimization=plan['optimization'], native_forward_arithmetic_changed=False,
        norm_VJP_arithmetic_changed=plan['optimization'] == 'mlp_reuse_norm_vjp',
        stats=stats, numerical_qualified=False, training_quality_qualified=False))


def rank_main(plan, output):
    retained = __import__('baseline32k-large-SFT600-observer-query600-worker-v1')
    rank = int(os.environ['LOCAL_RANK'])
    class Bridge(retained.Bridge):
        def close(self, *, failed=False):
            super().close(failed=failed)
            path = self.output / f'rank{self.rank}.SFT600-observer.json'
            value = base.read(path)
            value.update(stage=plan['mode'], attention=plan['attention'],
                         optimization=plan['optimization'], full600_stage_admitted=plan['mode'] == 'sustained')
            base.write(path, value)
    source, seams = render_factory(inspect.getsource(base.make_rank_run), plan['optimization'] == 'mlp_reuse_norm_vjp')
    namespace = {**base.__dict__, '_optimization_seams': seams,
                 '_projection_reuse': reuse.binding, '_optimized_norm_storage': norms,
                 '_write_optimization': write_optimization}
    exec(compile(source, str(__file__) + ':factory', 'exec'), namespace)
    provider = base.load(base.HERE / 'large_sft_native_pack_attention.py', 'optimized_native_pack')
    namespace['make_rank_run'](plan, Bridge(plan, output, rank), provider)(plan, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rank', action='store_true')
    args = parser.parse_args()
    plan = validate_plan(base.read(args.plan))
    if args.rank:
        rank_main(plan, args.output)
    else:
        controller = FunctionType(base.controller.__code__,
            {**base.__dict__, 'validate_plan': validate_plan, 'ENTRY': Path(__file__).resolve()}, 'controller')
        controller(args.plan.resolve(), args.output)


if __name__ == '__main__':
    main()
