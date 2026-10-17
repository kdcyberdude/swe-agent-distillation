"""Bounded group1 heterogeneous global-VJP pilot, optionally capture gradients."""
import os
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_group1_run as parent
    from . import large_sft_heterogeneous_attention as attention
    from . import large_sft_vjp_capture_run as capture
except ImportError:
    import large_sft_group1_run as parent
    import large_sft_heterogeneous_attention as attention
    import large_sft_vjp_capture_run as capture

base = parent.base
ALLOCATOR = {str(i):(28 if i in (0,1,5) else 23)*2**30 for i in range(6)}
REFERENCE_FIRST_GRADIENT = 2.2446584701538086


def render_factory(source,profile=False):
    source,seams = parent.render_factory(source,profile)
    before = '                _attention_provider=provider, _check_rank_lease=check_rank_lease,\n'
    assert source.count(before) == 1
    source = source.replace(before,before+'                attention_binding=provider.binding,\n',1)
    before = '                norm = float(norm_tensor)\n'
    after = before+'''                if repetition == 0:
                    require(abs(norm-plan['first_gradient_reference'])/plan['first_gradient_reference'] <= .05,
                            'Prospective first-gradient5percent gate')
'''
    return source,seams+[(before,after,1)]


_group2_make = parent.specialize(parent.group2.make_run,[
    ("'expand_transport_bound':lambda value:value,'head_binding':group2.head_binding",
     "'expand_transport_bound':parent.storage.expand_transport_bound,'head_binding':group2.head_binding",1)])


def make_run(plan,bridge,ignored,profile=None):
    group2 = SimpleNamespace(**{**vars(parent.group2),'make_run':_group2_make})
    function = FunctionType(parent.make_run.__code__,{**vars(parent),'group2':group2,
        'render_factory':render_factory,
        'mlp_binding':capture.mlp_binding if plan.get('capture_actual_linear_VJP') else parent.mlp_binding},'make_run')
    return function(plan,bridge,attention.factory(plan),profile)


def rank_main(plan,output):
    os.environ['LARGE_SFT_HETEROGENEOUS_OUTPUT'] = str(output)
    os.environ['LARGE_SFT_VJP_CAPTURE_OUTPUT'] = str(output)
    function = FunctionType(parent.rank_main.__code__,{**vars(parent),'make_run':make_run},'rank_main')
    return function(plan,output)


def validate_plan(plan):
    parent.validate_plan({**plan,'head_offload_4090':False,
        'cost':{**plan['cost'],'allocator_bytes':{str(i):22*2**30 for i in range(6)}}})
    assert plan['heterogeneous_global_VJP'] is True and plan['head_offload_4090'] is False
    assert plan['first_gradient_reference'] == REFERENCE_FIRST_GRADIENT
    assert plan['cost']['allocator_bytes'] == ALLOCATOR
    assert plan['mode'] == 'pilot' and plan['updates'] <= 2
    return plan


if __name__ == '__main__':
    main = FunctionType(parent.group2.main.__code__,{**vars(parent.group2),
        'rank_main':rank_main,'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
