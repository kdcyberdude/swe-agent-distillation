"""Reuse exact frozen input rows for one additional GPU2 local MLP cache.

Keep every training instruction, original diagnostic and packet observer.
Only pre-warm-up input storage and layer3 cache placement change.
"""
from pathlib import Path
from types import FunctionType,SimpleNamespace
try:
    from . import large_sft_fresh_async_completion_model as parent
    from . import large_sft_frozen_embedding_rows as rows
except ImportError:
    import large_sft_fresh_async_completion_model as parent
    import large_sft_frozen_embedding_rows as rows

base=parent.base
completion=parent.completion
reference=parent.parent.pilot.parent.parent.parent.reference
native_wrapper=parent.native_execution
native_execute=native_wrapper.__globals__['execute']
OLD_GPU_MLP=tuple(native_execute.__globals__['GPU_MLP'])
GPU_MLP=tuple(sorted({3,*OLD_GPU_MLP}))
assert len(OLD_GPU_MLP)==31 and len(GPU_MLP)==32 and 3 not in OLD_GPU_MLP
execute=FunctionType(native_execute.__code__,{**native_execute.__globals__,'GPU_MLP':GPU_MLP},'make_execution')
execute_native=FunctionType(native_wrapper.__code__,{**native_wrapper.__globals__,'execute':execute},'make_execution')


def make_native(scope):
    policy=scope['policy'];torch=scope['torch']
    if scope['stage_index']==0:
        assert scope['rank']==2 and tuple(policy.text_model.embed_tokens.weight.shape)==(262144,5376)
        selected=rows.tokens(scope['examples']);assert len(selected)==4531
        proof=rows.install(torch,policy.text_model.embed_tokens,policy.lm_head,selected)
        assert proof['measured_requested_byte_decrease_after_CUDA_join']==proof['freed_logical_bytes']==2767757824
        assert proof['selected_scaled_embedding_words_exact']==24358656 and proof['original_parameter_object_released']
        scope['report']['frozen_input_embedding_rows']=proof
        torch.cuda.empty_cache()
    elif scope['stage_index']==5:
        assert scope['rank']==5 and policy.lm_head.weight is policy.text_model.embed_tokens.weight
        assert tuple(policy.lm_head.weight.shape)==(262144,5376) and not policy.lm_head.weight.requires_grad
        scope['report']['full_tied_LM_head_shape']=[262144,5376]
    return execute_native(scope)


make_execution=FunctionType(parent.make_execution.__code__,{**parent.make_execution.__globals__,'native_execution':make_native},'make_execution')
schedule=SimpleNamespace(**{**vars(parent.worker.__globals__['schedule']),'GPU_MLP':GPU_MLP})
worker=FunctionType(parent.worker.__code__,{**parent.worker.__globals__,'_make_execution':make_execution,'schedule':schedule},'rank_main')
owned_rank=FunctionType(parent.owned_rank.__code__,{**parent.owned_rank.__globals__,'_worker':worker},'rank_main')
bound_rank=FunctionType(parent.bound_rank.__code__,{**parent.bound_rank.__globals__,'owned_rank':owned_rank},'rank_main')
bound_outer=FunctionType(parent.bound_outer.__code__,{**parent.bound_outer.__globals__,'bound_rank':bound_rank},'rank_main')
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'bound_outer':bound_outer},'rank_main')
METADATA={'row_cache_control_plan','row_cache_control_readout','embedding_rows_operation','row_cache_memory_review'}


def validate_plan(plan):
    previous=reference(plan['row_cache_control_plan']);parent.validate_plan(previous)
    allowed=parent.parent.IDENTITY|METADATA|{'token_GPU_MLP'}
    assert set(plan)-set(previous)<=allowed
    assert all(plan.get(key)==value for key,value in previous.items() if key not in allowed),'Preserve training arithmetic, natural documents, objective, optimizer, diagnostics, schedule and caps'
    assert previous['token_GPU_MLP']==list(OLD_GPU_MLP) and plan['token_GPU_MLP']==list(GPU_MLP)
    control=reference(plan['row_cache_control_readout'])
    assert control['passed'] and control['actual_packet_completion_GPU_execution_verified']
    assert control['all_original_per_update_finite_Adam_SHA_change_replica_and_gradient_file_checks_retained']
    proof=reference(plan['embedding_rows_operation']);assert proof['passed'] and proof['all4531_native_scaled_rows_and_release_passed']
    assert not proof['actual_model_memory_qualified'] and not proof['MFU_qualified'] and proof['actual_SFT_FLOPs_credited']==0
    row=proof['frozen_rows'];assert row['selected_scaled_embedding_words_exact']==24358656 and row['original_parameter_object_released']
    assert row['freed_logical_bytes']==row['measured_requested_byte_decrease_after_CUDA_join']==2767757824
    assert proof['checkpoint']['stat']==plan['checkpoint_identity']['stat'] and proof['checkpoint']['header_sha256']==plan['checkpoint_identity']['header_sha256']
    paths=[str(Path(rows.__file__).absolute()),plan['inputs']]
    paths.extend(path for path in proof['source_sha256'] if '/grpo_workstation_lab/adapters/' in path)
    for path in paths:assert plan['source_sha256'][path]==proof['source_sha256'][path]==base.sha(path),'Use the exact GPU-tested row helper, factory and fixture'
    review=reference(plan['row_cache_memory_review']);assert review['control_plan']==plan['row_cache_control_plan'] and review['embedding_operation']==plan['embedding_rows_operation']
    assert review['old_GPU2_sites']==[4,6,7,8] and review['new_GPU2_sites']==[3,4,6,7,8] and review['total_cache_sites']==32
    assert review['fixed_live_packet_bound']==40 and review['extra_record_bytes']==40*(2*1024*48384+4*(1024*48384//128))
    assert review['scratch_allowance_bytes']==128*2**20 and review['embedding_release_bytes']==2767757824
    expected=review['baseline_peak_allocated_bytes']+review['external_KV_bytes']+review['extra_record_bytes']-review['embedding_release_bytes']+review['scratch_allowance_bytes']
    assert review['conditional_live_bytes']==expected<review['GPU2_cap_bytes']==22*2**30 and not review['actual_model_memory_qualified']
    projected={key:value for key,value in plan.items() if key not in METADATA};projected['token_GPU_MLP']=previous['token_GPU_MLP']
    checked=parent.validate_plan(projected)
    return {**plan,'_checkpoint_identity_verified':checked['_checkpoint_identity_verified']}


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__,'__doc__':__doc__},'main')


if __name__=='__main__':main()
