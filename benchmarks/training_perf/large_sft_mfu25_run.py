"""Bounded opt-in attention experiments on the retained QKV/global SFT worker.

The native-pack backward, documents, LoRA, loss and Adam contract stay fixed.
Forward arithmetic and norm reduction selection are explicit in every receipt.
"""
import argparse
import inspect
import os
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_qkv_global as parent
    from . import large_sft_profile as profiling
    from . import large_sft_rmsnorm_native_reductions as native_norms
except ImportError:
    import large_sft_qkv_global as parent
    import large_sft_profile as profiling
    import large_sft_rmsnorm_native_reductions as native_norms

cached = parent.parent.parent
optimized = cached.parent
base = optimized.base
PROVIDERS = {
    'native_pack': 'large_sft_native_pack_attention.py',
    'local_dual_native': 'large_sft_local_dual_native_attention.py',
    'dual_flash': 'large_sft_dual_flash_attention.py',
}


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['forward_provider'] in PROVIDERS
    assert type(plan['norm_native_reductions']) is bool
    if plan.get('profile'):
        profiling.validate_plan(plan)
    return plan


def render_factory(source, profile=False):
    source, seams = cached.render_factory(source, True)
    if profile:
        seams += [(cached.TAIL_AFTER, '                _profile.start(locals())\n' + cached.TAIL_AFTER, 1),
                  profiling.SEAMS[1]]
        before = '                _saved_tail_forward=_saved_tail_forward)\n'
        after = '                _saved_tail_forward=_saved_tail_forward, _profile=_profile)\n'
        assert source.count(before) == 1
        source = source.replace(before, after, 1)
    return source, seams


def make_run(plan, bridge, provider, profile=None):
    source, seams = render_factory(inspect.getsource(base.make_rank_run), profile is not None)
    namespace = {**vars(base), '_optimization_seams': seams,
        '_projection_reuse': optimized.reuse.binding,
        '_optimized_norm_storage': native_norms if plan['norm_native_reductions'] else optimized.norms,
        '_write_optimization': optimized.write_optimization,
        '_qv_reuse': parent.parent.qkv.binding,
        '_tail_checkpoint': parent.saved.binding,
        '_saved_tail_forward': parent.saved.grouped_forward,
        '_write_extension': parent.write_extension, '_profile': profile}
    exec(compile(source, str(__file__) + ':factory', 'exec'), namespace)
    return namespace['make_rank_run'](plan, bridge, provider)


def rank_main(plan, output):
    retained = __import__('baseline32k-large-SFT600-observer-query600-worker-v1')
    rank = int(os.environ['LOCAL_RANK'])
    class Bridge(retained.Bridge):
        def close(self, *, failed=False):
            super().close(failed=failed)
            path = output / f'rank{rank}.SFT600-observer.json'
            value = base.read(path)
            value.update(stage=plan['mode'], attention=plan['attention'],
                forward_provider=plan['forward_provider'],
                norm_native_reductions=plan['norm_native_reductions'],
                full600_stage_admitted=plan['mode'] == 'sustained' and not plan.get('profile'))
            base.write(path, value)
    provider = base.load(base.HERE / PROVIDERS[plan['forward_provider']], 'mfu25_attention')
    profile = None
    if plan.get('profile'):
        profile = profiling.Profile(plan, output)
        provider = profiling.provider_with_labels(provider)
    make_run(plan, Bridge(plan, output, rank), provider, profile)(plan, output)
    if profile is not None:
        profile.finish()
    base.write(output / f'rank{rank}.mfu25-configuration.json', dict(
        forward_provider=plan['forward_provider'],
        norm_native_reductions=plan['norm_native_reductions'],
        instrumented=profile is not None,
        numerical_qualified=False, training_quality_qualified=False))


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
            {**vars(base), 'validate_plan': validate_plan, 'ENTRY': Path(__file__).resolve()}, 'controller')
        controller(args.plan.absolute(), args.output)


if __name__ == '__main__':
    main()
