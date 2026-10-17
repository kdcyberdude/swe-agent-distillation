"""Bounded work-sharing plus selective BF16/FP32 VJP tiling pilot."""
from contextlib import contextmanager
import os
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_heterogeneous_run as parent
    from . import large_sft_bf16_vjp as vjp
except ImportError:
    import large_sft_heterogeneous_run as parent
    import large_sft_bf16_vjp as vjp

base = parent.base
GRADIENTS = [2.2450740337371826,2.2450740337371826,2.2899341583251953]
STATS = []


@contextmanager
def mlp_binding(policy,torch,weights,*,enabled=False):
    with parent.parent.mlp_binding(policy,torch,weights,enabled=enabled) as stats, \
            vjp.binding(policy,weights,rank=int(os.environ['LOCAL_RANK']),enabled=enabled) as measured:
        stats['selective_BF16_FP32_VJP'] = measured
        try:yield stats
        finally:STATS.append(measured)


def render_factory(source,profile=False):
    source,seams = parent.render_factory(source,profile)
    result = []
    for before,after,count in seams:
        if before == '                norm = float(norm_tensor)\n':
            after += '''                require(abs(norm-plan['reference_gradient_norms'][repetition])/plan['reference_gradient_norms'][repetition] <= .05,
                        'Prospective matched2update gradient-trajectory5percent gate')
'''
        result.append((before,after,count))
    return source,result


def make_run(*args):
    group1 = SimpleNamespace(**{**vars(parent.parent),'mlp_binding':mlp_binding})
    function = FunctionType(parent.make_run.__code__,{**vars(parent),'parent':group1,
        'render_factory':render_factory},'make_run',parent.make_run.__defaults__)
    return function(*args)


def rank_main(plan,output):
    function = FunctionType(parent.rank_main.__code__,{**vars(parent),'make_run':make_run},'rank_main')
    try:return function(plan,output)
    finally:base.write(output/f'rank{os.environ["LOCAL_RANK"]}.bf16-vjp.json',STATS)


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['capture_actual_linear_VJP'] is False
    assert plan['selective_BF16_FP32_VJP'] is True
    assert plan['reference_gradient_norms'] == GRADIENTS
    assert plan['updates'] == 2
    return plan


if __name__ == '__main__':
    from pathlib import Path
    group2 = parent.parent.group2
    main = FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
