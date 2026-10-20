"""Reuse exact frozen BF16 weights on GPUs1/5 with all33 caches unchanged."""
from contextlib import contextmanager
from types import FunctionType,SimpleNamespace
try:
    from . import large_sft_fresh_cache33_model as parent
except ImportError:
    import large_sft_fresh_cache33_model as parent
base=parent.base;reference=parent.reference;GPU_MLP=parent.GPU_MLP;ADDED=parent.ADDED
reuse=parent.parent
SELECTED=parent.SELECTED;RESIDENT_BYTES=parent.RESIDENT_BYTES
def stems(first):
    return tuple(f'model.language_model.layers.{first+offset//3}.mlp.{("gate","up","down")[offset%3]}_proj' for offset in range(10))
SELECTED_BY_RANK={1:stems(29),2:SELECTED,5:stems(48)}
RESIDENT_BY_RANK={rank:len(selected)*21504*5376*2 for rank,selected in SELECTED_BY_RANK.items()}
METADATA={'more5090_control_plan','more5090_control_readout','more5090_memory_review'}
IDENTITY={'schema','job_label','plan_path','artifact_directory','queue_directory','source_sha256','decision'}


def cache_factory(owner,layers,cap_bytes,rank):
    if rank in SELECTED_BY_RANK:return reuse.Cache(owner,layers,cap_bytes,rank,
        selected_stems=SELECTED_BY_RANK[rank],resident_cap_bytes=RESIDENT_BY_RANK[rank])
    return reuse.NativeCache(owner,layers,cap_bytes,rank)


def release(cache):
    if cache.stats['rank'] in SELECTED_BY_RANK:cache.release_resident_after_join()


original=reuse.native_binding.__wrapped__
native_binding=contextmanager(FunctionType(original.__code__,{**original.__globals__,'Cache':cache_factory,'_release':release},
    original.__name__,original.__defaults__,original.__closure__))
original=reuse.weights.__wrapped__
weights=contextmanager(FunctionType(original.__code__,{**original.__globals__,'native_binding':native_binding},
    original.__name__,original.__defaults__,original.__closure__))
worker=FunctionType(parent.worker.__code__,{**parent.worker.__globals__,'_resident':SimpleNamespace(binding=weights)},'rank_main')
owned_rank=FunctionType(parent.owned_rank.__code__,{**parent.owned_rank.__globals__,'_worker':worker},'rank_main')
bound_rank=FunctionType(parent.bound_rank.__code__,{**parent.bound_rank.__globals__,'owned_rank':owned_rank},'rank_main')
bound_outer=FunctionType(parent.bound_outer.__code__,{**parent.bound_outer.__globals__,'bound_rank':bound_rank},'rank_main')
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'bound_outer':bound_outer},'rank_main')


def validate_memory(proof,plan):
    assert not proof['actual_model_memory_qualified'] and not proof['reservation_and_fragmentation_qualified']
    assert proof['selected_stems_by_rank']=={str(rank):list(selected) for rank,selected in SELECTED_BY_RANK.items()}
    assert len(proof['cards'])==2
    for row,rank in zip(proof['cards'],(1,5),strict=True):
        assert row['rank']==rank and row['added_resident_bytes']==RESIDENT_BY_RANK[rank]==2312110080
        assert row['scratch_allowance_bytes']==256*2**20 and row['original_margin_bytes']==32*2**20
        assert row['original_cap_bytes']==plan['effective_allocator_caps_bytes'][str(rank)]==28*2**30
        expected=row['baseline_peak_allocated_bytes']+row['external_KV_bytes']+row['added_resident_bytes']+row['scratch_allowance_bytes']
        assert row['conditional_live_bytes']==expected<row['original_cap_bytes']-row['original_margin_bytes']


def validate_plan(plan):
    previous=reference(plan['more5090_control_plan']);checked=parent.validate_plan(previous)
    assert set(plan)-set(previous)<=METADATA|IDENTITY
    assert all(plan.get(key)==value for key,value in previous.items() if key not in METADATA|IDENTITY),'Only frozen-weight residency on GPUs1/5 may change'
    control=reference(plan['more5090_control_readout'])
    assert control['passed'] and control['all18_owned_gradient_words_exact'] and control['all880_endpoint_words_exact'] and control['total_cache_sites']==33
    proof=reference(plan['more5090_memory_review']);validate_memory(proof,plan)
    for row in proof['cards']:
        result=reference(row['source'])
        assert row['baseline_peak_allocated_bytes']==result['peak_GPU_allocated_bytes'] and row['external_KV_bytes']==result['external_KV_physical_bytes']
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    return {**plan,'_checkpoint_identity_verified':checked['_checkpoint_identity_verified']}


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__,'__doc__':__doc__},'main')
if __name__=='__main__':main()
