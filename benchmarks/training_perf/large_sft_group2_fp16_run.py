"""Group2+exact decode cache with qualified global-only FP16 forward."""
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_group2_cache_run as parent
except ImportError:
    import large_sft_group2_cache_run as parent


def validate_plan(plan):
    parent.validate_plan({**plan,'forward_provider':'fused_local_vjp'})
    assert plan['forward_provider']=='global_fp16_forward'
    return plan


def rank_main(*args):
    group2=parent.parent
    def load(path,name):
        if name=='group2_attention':path=group2.base.HERE/'large_sft_global_fp16_forward.py'
        return group2.base.load(path,name)
    base=SimpleNamespace(**{**vars(group2.base),'load':load})
    proxy=SimpleNamespace(**{**vars(group2),'base':base})
    function=FunctionType(parent.rank_main.__code__,{**vars(parent),'parent':proxy},'rank_main')
    return function(*args)


if __name__=='__main__':
    group2=parent.parent
    main=FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
