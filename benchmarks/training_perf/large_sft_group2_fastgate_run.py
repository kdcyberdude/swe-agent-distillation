"""Native-forward group2/cache worker with unchanged gates and100us polling."""
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_group2_cache_run as parent
    from . import large_sft_fastgate as fastgate
except ImportError:
    import large_sft_group2_cache_run as parent
    import large_sft_fastgate as fastgate


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['cohort_poll_seconds']==fastgate.POLL_SECONDS
    return plan


def make_run(*args):
    group2=parent.parent
    def cursor(module):return fastgate.bind(group2.group2.cursor(module))
    helpers=SimpleNamespace(**{**vars(group2.group2),'cursor':cursor})
    proxy=SimpleNamespace(**{**vars(group2),'group2':helpers})
    function=FunctionType(parent.make_run.__code__,{**vars(parent),'parent':proxy},'make_run')
    return function(*args)


def rank_main(*args):
    function=FunctionType(parent.rank_main.__code__,{**vars(parent),'make_run':make_run},'rank_main')
    return function(*args)


if __name__=='__main__':
    group2=parent.parent
    main=FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
