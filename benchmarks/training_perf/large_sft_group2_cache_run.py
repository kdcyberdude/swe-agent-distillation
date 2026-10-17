"""Two-layer group worker with exact one-layer frozen-weight decode reuse."""
from contextlib import contextmanager
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_group2_run as parent
    from . import large_sft_decode_cache as cache
except ImportError:
    import large_sft_group2_run as parent
    import large_sft_decode_cache as cache


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['decode_cache'] is True
    return plan


def saved_provider(indices):
    provider=parent.group2.saved_provider(indices)
    original=provider.binding
    @contextmanager
    def binding(policy,weights,*,enabled=False):
        with cache.binding(weights,enabled=enabled) as stats, original(policy,weights,enabled=enabled) as saved_stats:
            saved_stats['decode_cache']=stats
            yield saved_stats
    provider.binding=binding
    return provider


def make_run(*args):
    proxy=SimpleNamespace(**{**vars(parent.group2),'saved_provider':saved_provider})
    function=FunctionType(parent.make_run.__code__,{**vars(parent),'group2':proxy},'make_run',parent.make_run.__defaults__)
    return function(*args)


def rank_main(*args):
    function=FunctionType(parent.rank_main.__code__,{**vars(parent),'make_run':make_run},'rank_main')
    result=function(*args)
    import os
    rank=int(os.environ['LOCAL_RANK']);output=args[1]
    stats=parent.base.read(output/f'rank{rank}.native_reuse_extension.json')['saved_group_layer']['decode_cache']
    assert stats['restored'] and stats['hits']>0 and 0<stats['maximum_bytes']<=cache.MAX_BYTES
    parent.base.write(output/f'rank{rank}.decode-cache.json',stats)
    return result


if __name__=='__main__':
    main=FunctionType(parent.main.__code__,{**vars(parent),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
