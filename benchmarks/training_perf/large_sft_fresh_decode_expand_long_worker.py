"""CPU foundation for unchanged seeded updates with the exact expanded storage.

No launch entrypoint or sustained/quality admission. Keep the existing common600
stopping protocol, matched initialization and every original diagnostic.
"""
from types import FunctionType,SimpleNamespace
try:
    from . import large_sft_fresh_async_sustained_worker as foundation
    from . import large_sft_fresh_decode_expand_model as pilot
except ImportError:
    import large_sft_fresh_async_sustained_worker as foundation
    import large_sft_fresh_decode_expand_model as pilot

make_native=FunctionType(pilot.parent.make_native.__code__,{**pilot.parent.make_native.__globals__,'execute_native':foundation.native_execution},'make_native')
native_execution=FunctionType(foundation.parent.make_execution.__code__,{**foundation.parent.make_execution.__globals__,'native_execution':make_native},'make_execution')
make_execution=FunctionType(pilot.make_execution.__code__,{**pilot.make_execution.__globals__,'native_execution':native_execution},'make_execution')
worker=FunctionType(foundation.worker.__code__,{**foundation.worker.__globals__,'_make_execution':make_execution,
    '_resident':SimpleNamespace(binding=pilot.weights),'__doc__':__doc__},'rank_main')
owned_rank=FunctionType(foundation.owned_rank.__code__,{**foundation.owned_rank.__globals__,'_worker':worker},'rank_main')
bound_rank=FunctionType(foundation.bound_rank.__code__,{**foundation.bound_rank.__globals__,'owned_rank':owned_rank},'rank_main')
bound_outer=FunctionType(foundation.bound_outer.__code__,{**foundation.bound_outer.__globals__,'bound_rank':bound_rank},'rank_main')
rank_main=FunctionType(foundation.rank_main.__code__,{**foundation.rank_main.__globals__,'bound_outer':bound_outer},'rank_main')
