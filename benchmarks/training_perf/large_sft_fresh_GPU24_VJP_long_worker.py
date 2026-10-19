"""CPU foundation: same two-card VJPs, seeds7/11 and bounded common600 work.

Reuse the original update checks and completion observer. Per-update gradient
tensor exports and the short pilot's extra digest timers are absent. This has
no launch entrypoint or sustained/quality admission.
"""
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_fresh_GPU4_VJP_long_worker as foundation
    from . import large_sft_fresh_GPU24_VJP_model as pilot
except ImportError:
    import large_sft_fresh_GPU4_VJP_long_worker as foundation
    import large_sft_fresh_GPU24_VJP_model as pilot


worker=FunctionType(foundation.worker.__code__,{**foundation.worker.__globals__,
    '_resident':SimpleNamespace(binding=pilot.weights),'__doc__':__doc__},'rank_main')
owned_rank=FunctionType(foundation.owned_rank.__code__,{**foundation.owned_rank.__globals__,'_worker':worker},'rank_main')
rank_main=FunctionType(pilot.bound_rank.__code__,{**pilot.bound_rank.__globals__,'owned_rank':owned_rank},'rank_main')
