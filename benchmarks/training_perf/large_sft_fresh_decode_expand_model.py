"""Reuse exact frozen matrices on the remaining measured slow stages."""
from contextlib import contextmanager
from types import FunctionType,SimpleNamespace
try:
    from . import large_sft_fresh_decode_reuse_model as parent
except ImportError:
    import large_sft_fresh_decode_reuse_model as parent
base=parent.base;reference=parent.reference;GPU_MLP=parent.GPU_MLP
def stems(first,count):
    return tuple(f'model.language_model.layers.{first+offset//3}.mlp.{("gate","up","down")[offset%3]}_proj' for offset in range(count))
SELECTED_BY_RANK={0:stems(9,4),2:parent.SELECTED,4:stems(41,8)}
RESIDENT_BY_RANK={rank:len(selected)*21504*5376*2 for rank,selected in SELECTED_BY_RANK.items()}


def cache_factory(owner,layers,cap_bytes,rank):
    if rank in SELECTED_BY_RANK:return parent.Cache(owner,layers,cap_bytes,rank,
        selected_stems=SELECTED_BY_RANK[rank],resident_cap_bytes=RESIDENT_BY_RANK[rank])
    return parent.NativeCache(owner,layers,cap_bytes,rank)


def release(cache):
    if cache.stats['rank'] in SELECTED_BY_RANK:cache.release_resident_after_join()


original=parent.native_binding.__wrapped__
native_binding=contextmanager(FunctionType(original.__code__,{**original.__globals__,'Cache':cache_factory,'_release':release},
    original.__name__,original.__defaults__,original.__closure__))
original=parent.weights.__wrapped__
weights=contextmanager(FunctionType(original.__code__,{**original.__globals__,'native_binding':native_binding},
    original.__name__,original.__defaults__,original.__closure__))


def lookahead_binding(*,rank):
    # Both existing bindings use the same enqueue/ownership implementation.
    return parent.lookahead_binding(rank=rank) if rank==2 else parent.lookahead.binding(rank=rank)


make_execution=FunctionType(parent.make_execution.__code__,{**parent.make_execution.__globals__,'lookahead_binding':lookahead_binding},'make_execution')
worker=FunctionType(parent.worker.__code__,{**parent.worker.__globals__,'_make_execution':make_execution,'_resident':SimpleNamespace(binding=weights)},'rank_main')
owned_rank=FunctionType(parent.owned_rank.__code__,{**parent.owned_rank.__globals__,'_worker':worker},'rank_main')
bound_rank=FunctionType(parent.bound_rank.__code__,{**parent.bound_rank.__globals__,'owned_rank':owned_rank},'rank_main')
bound_outer=FunctionType(parent.bound_outer.__code__,{**parent.bound_outer.__globals__,'bound_rank':bound_rank},'rank_main')
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'bound_outer':bound_outer},'rank_main')
METADATA={'expanded_reuse_control_plan','expanded_reuse_control_readout','expanded_reuse_memory_review'}


def validate_plan(plan):
    previous=reference(plan['expanded_reuse_control_plan']);parent.validate_plan(previous)
    allowed=parent.parent.parent.IDENTITY|METADATA
    assert set(plan)-set(previous)<=allowed
    assert all(plan.get(key)==value for key,value in previous.items() if key not in allowed),'Only declared frozen storage/host-prefetch domains may change'
    control=reference(plan['expanded_reuse_control_readout'])
    assert control['passed'] and control['all18_owned_gradient_words_exact'] and control['all880_endpoint_words_exact']
    assert control['actual_packet_completion_GPU_execution_verified'] and control['total_cache_sites']==31
    memory=reference(plan['expanded_reuse_memory_review']);assert memory['control_plan']==plan['expanded_reuse_control_plan']
    assert memory['selected_stems_by_rank']=={str(rank):list(selected) for rank,selected in SELECTED_BY_RANK.items()}
    assert len(memory['cards'])==6 and not memory['actual_model_memory_qualified']
    for rank,row in enumerate(memory['cards']):
        assert row['rank']==rank and row['added_resident_bytes']==(0 if rank==2 else RESIDENT_BY_RANK.get(rank,0))
        assert row['extra_lookahead_bytes']==(0 if rank==2 else 192*2**20) and row['scratch_allowance_bytes']==256*2**20
        bound=row['baseline_peak_allocated_bytes']+row['external_KV_bytes']+row['added_resident_bytes']+row['extra_lookahead_bytes']+row['scratch_allowance_bytes']
        assert row['conditional_live_bytes']==bound<row['original_cap_bytes']==(28 if rank in (0,1,5) else 22)*2**30
    checked=parent.validate_plan({key:value for key,value in plan.items() if key not in METADATA})
    return {**plan,'_checkpoint_identity_verified':checked['_checkpoint_identity_verified']}


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__,'__doc__':__doc__},'main')


if __name__=='__main__':main()
