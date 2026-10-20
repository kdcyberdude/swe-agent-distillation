"""Keep exact current training while moving two local MLP records from host to GPU.

GPU4layer46/GPU5layer52 use the existing integer codec. GPU2 storage, all31
existing caches, native arithmetic, update diagnostics and hard caps survive.
"""
from types import FunctionType,SimpleNamespace
try:
    from . import large_sft_fresh_decode_reuse_model as parent
except ImportError:
    import large_sft_fresh_decode_reuse_model as parent
base=parent.base;reference=parent.reference;SELECTED=parent.SELECTED;RESIDENT_BYTES=parent.RESIDENT_BYTES
ADDED={4:46,5:52};GPU_MLP=tuple(sorted((*parent.GPU_MLP,*ADDED.values())))
assert len(GPU_MLP)==33 and len(set(GPU_MLP)-set(parent.GPU_MLP))==2 and 47 in GPU_MLP
execute=FunctionType(parent.row_setup.native_execute.__code__,{**parent.row_setup.native_execute.__globals__,'GPU_MLP':GPU_MLP},'make_execution')
execute_native=FunctionType(parent.row_setup.native_wrapper.__code__,{**parent.row_setup.native_wrapper.__globals__,'execute':execute},'make_execution')
make_native=FunctionType(parent.make_native.__code__,{**parent.make_native.__globals__,'execute_native':execute_native},'make_native')
native_execution=FunctionType(parent.native_execution.__code__,{**parent.native_execution.__globals__,'native_execution':make_native},'make_execution')
make_execution=FunctionType(parent.make_execution.__code__,{**parent.make_execution.__globals__,'native_execution':native_execution},'make_execution')
schedule=SimpleNamespace(**{**vars(parent.worker.__globals__['schedule']),'GPU_MLP':GPU_MLP})
worker=FunctionType(parent.worker.__code__,{**parent.worker.__globals__,'_make_execution':make_execution,'schedule':schedule},'rank_main')
owned_rank=FunctionType(parent.owned_rank.__code__,{**parent.owned_rank.__globals__,'_worker':worker},'rank_main')
bound_rank=FunctionType(parent.bound_rank.__code__,{**parent.bound_rank.__globals__,'owned_rank':owned_rank},'rank_main')
bound_outer=FunctionType(parent.bound_outer.__code__,{**parent.bound_outer.__globals__,'bound_rank':bound_rank},'rank_main')
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'bound_outer':bound_outer},'rank_main')
METADATA={'cache33_control_plan','cache33_control_readout','cache33_memory_review'}


def validate_plan(plan):
    previous=reference(plan['cache33_control_plan']);parent.validate_plan(previous)
    allowed=parent.parent.parent.IDENTITY|METADATA|{'token_GPU_MLP'}
    assert set(plan)-set(previous)<=allowed
    assert all(plan.get(key)==value for key,value in previous.items() if key not in allowed),'Preserve exact current objective, arithmetic, schedule, diagnostics and every original cap'
    assert previous['token_GPU_MLP']==list(parent.GPU_MLP) and plan['token_GPU_MLP']==list(GPU_MLP)
    control=reference(plan['cache33_control_readout'])
    assert control['passed'] and control['all18_owned_gradient_words_exact'] and control['all880_endpoint_words_exact']
    assert control['actual_packet_completion_GPU_execution_verified'] and control['total_cache_sites']==31
    memory=reference(plan['cache33_memory_review']);selected={row['rank']:row for row in memory['candidates'] if row['rank'] in ADDED}
    assert set(selected)==set(ADDED) and not memory['GPU2_retry_admitted']
    for rank,row in selected.items():
        assert row['proposed_layer']==ADDED[rank] and row['slots']=={4:35,5:32}[rank]
        assert row['worst_all_escape_additional_record_bytes']==row['slots']*(2*1024*48384+4*(1024*48384//128))
        assert row['scratch_allowance_bytes']==128*2**20 and row['original_margin_bytes']==32*2**20
        expected=row['baseline_peak_allocated_bytes']+row['external_KV_bytes']+row['worst_all_escape_additional_record_bytes']+row['scratch_allowance_bytes']
        assert row['conditional_live_bytes']==expected<row['original_cap_bytes']-row['original_margin_bytes']
        assert row['original_cap_bytes']==plan['effective_allocator_caps_bytes'][str(rank)]==(22 if rank==4 else 28)*2**30
        assert row['conditional_worst_record_bound_fits'] and not row['actual_model_memory_admitted'] and not row['reservation_and_fragmentation_qualified']
    projected={key:value for key,value in plan.items() if key not in METADATA};projected['token_GPU_MLP']=previous['token_GPU_MLP']
    checked=parent.validate_plan(projected)
    return {**plan,'_checkpoint_identity_verified':checked['_checkpoint_identity_verified']}


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__,'__doc__':__doc__},'main')


if __name__=='__main__':main()
