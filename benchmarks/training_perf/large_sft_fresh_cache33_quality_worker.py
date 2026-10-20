"""Same33-cache training at a fixed longer seed11 endpoint; CPU foundation only.

No launch or quality admission. Keep the actual update and all diagnostics;
replace only common600 stopping by the matched12/13 completed-update count.
The existing clock-metadata collective remains, without changing gradients.
"""
from types import FunctionType
try:
    from . import large_sft_fresh_cache33_long_worker as parent
except ImportError:
    import large_sft_fresh_cache33_long_worker as parent


def completed_update(scope):
    target=scope['plan']['updates'];assert type(target) is int and target in (12,13)
    assert scope['plan']['seed']==11
    repetition=scope['repetition'];assert 1<=repetition<=target
    common600=parent.foundation.progress.completed_update(scope)
    history=scope['report'].setdefault('fixed_quality_update_stop',[])
    assert len(history)==repetition-1
    history.append(dict(repetition=repetition,target=target,all6_completed_same_update=True,
        original_common600_diagnostic=common600,stop=repetition==target))
    return repetition==target


worker=FunctionType(parent.worker.__code__,{**parent.worker.__globals__,'_completed_update':completed_update,'__doc__':__doc__},'rank_main')
owned_rank=FunctionType(parent.owned_rank.__code__,{**parent.owned_rank.__globals__,'_worker':worker},'rank_main')
bound_rank=FunctionType(parent.bound_rank.__code__,{**parent.bound_rank.__globals__,'owned_rank':owned_rank},'rank_main')
bound_outer=FunctionType(parent.bound_outer.__code__,{**parent.bound_outer.__globals__,'bound_rank':bound_rank},'rank_main')
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'bound_outer':bound_outer},'rank_main')
