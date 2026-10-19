"""CPU foundation for the cache47/GPU4-VJP common600 and seeds7/11 runs.

Keep the short pilot's arithmetic and cache placement, with the existing bounded
completion observer and seed/stop foundation. This has no launch entrypoint:
closed-pilot, quality/cost admission, counters and GPU validation remain required.
"""
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_fresh_long_worker as foundation
    from . import large_sft_fresh_GPU4_VJP_model as pilot
except ImportError:
    import large_sft_fresh_long_worker as foundation
    import large_sft_fresh_GPU4_VJP_model as pilot


make_execution=FunctionType(foundation.make_execution.__code__,
    {**foundation.make_execution.__globals__,'GPU_MLP':pilot.GPU_MLP},'make_execution')
worker=FunctionType(foundation.worker.__code__,{**foundation.worker.__globals__,
    '_make_execution':make_execution,'_resident':SimpleNamespace(binding=pilot.weights),
    'schedule':pilot.schedule},'rank_main')
owned_rank=FunctionType(foundation.owned_rank.__code__,{**foundation.owned_rank.__globals__,
    '_worker':worker,'anchors':pilot.parent.placement},'rank_main')
rank_main=FunctionType(pilot.bound_rank.__code__,{**pilot.bound_rank.__globals__,
    'owned_rank':owned_rank},'rank_main')
