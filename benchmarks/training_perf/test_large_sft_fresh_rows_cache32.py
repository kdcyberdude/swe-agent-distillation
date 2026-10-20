from copy import deepcopy
from types import SimpleNamespace
import pytest
from benchmarks.training_perf import large_sft_fresh_rows_cache32_model as model
from benchmarks.training_perf import large_sft_fresh_rows_cache32_readout as reader


def test_both_actual_cache_selectors_and_all_original_training_diagnostics_are_bound():
    assert set(model.GPU_MLP)-set(model.OLD_GPU_MLP)=={3} and len(model.GPU_MLP)==32
    assert model.worker.__code__ is model.parent.worker.__code__
    assert model.worker.__globals__=={**model.parent.worker.__globals__,'_make_execution':model.make_execution,'schedule':model.schedule}
    assert model.execute.__globals__['GPU_MLP']==model.schedule.GPU_MLP==model.GPU_MLP
    assert model.execute_native.__globals__['execute'] is model.execute
    assert model.make_execution.__globals__['native_execution'] is model.make_native
    assert model.owned_rank.__globals__['_worker'] is model.worker
    assert model.bound_rank.__globals__['owned_rank'] is model.owned_rank
    assert model.bound_outer.__globals__['bound_rank'] is model.bound_rank
    assert model.rank_main.__globals__['bound_outer'] is model.bound_outer
    assert model.main.__globals__['rank_main'] is model.rank_main
    assert reader.validate_results.__code__ is reader.parent.validate_results.__code__
    assert reader.validate_results.__globals__['legacy'].GPU_MLP==reader.legacy.schedule.GPU_MLP==model.GPU_MLP
    assert reader.validate_results.__globals__['model'].validate_plan is reader.closed_validate
    assert reader.read_model.__globals__['validate_results'] is reader.validate_results
    assert reader.read_async.__globals__['read_model'] is reader.read_model
    assert reader.read_completion.__globals__['read_async'] is reader.read_async


def test_only_GPU2_replaces_rows_and_flushes_before_stage_creation_GPU5_keeps_full_head(monkeypatch):
    calls=[];weight=SimpleNamespace(shape=(262144,5376),requires_grad=False)
    policy=SimpleNamespace(text_model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=weight)),lm_head=SimpleNamespace(weight=weight))
    proof=dict(measured_requested_byte_decrease_after_CUDA_join=2767757824,freed_logical_bytes=2767757824,
        selected_scaled_embedding_words_exact=24358656,original_parameter_object_released=True)
    monkeypatch.setattr(model.rows,'tokens',lambda examples:list(range(4531)))
    def install(torch,embedding,head,rows):calls.append('install');assert embedding is policy.text_model.embed_tokens;return proof
    monkeypatch.setattr(model.rows,'install',install)
    monkeypatch.setattr(model,'execute_native',lambda scope:calls.append(('execute',scope['rank'])) or 'same')
    torch=SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda:calls.append('empty_cache')))
    for rank,stage in ((2,0),(0,1),(3,2),(1,3),(4,4),(5,5)):
        scope=dict(policy=policy,torch=torch,rank=rank,stage_index=stage,report={},examples=[])
        assert model.make_native(scope)=='same'
        assert ('frozen_input_embedding_rows' in scope['report'])==(rank==2)
        assert ('full_tied_LM_head_shape' in scope['report'])==(rank==5)
    assert calls==['install','empty_cache',('execute',2),('execute',0),('execute',3),('execute',1),('execute',4),('execute',5)]
    policy.lm_head.weight=SimpleNamespace(shape=(4531,5376),requires_grad=False)
    with pytest.raises(AssertionError):model.make_native(dict(policy=policy,torch=torch,rank=5,stage_index=5,report={}))


def admitted(monkeypatch):
    helper=str(model.Path(model.rows.__file__).absolute());sources={helper:'pin','inputs':'pin'}
    previous=dict(token_GPU_MLP=list(model.OLD_GPU_MLP),inputs='inputs',checkpoint_identity=dict(stat=[1,2,3,4],header_sha256='header'),
        source_sha256=sources,operation={'targets':2027},updates=2,cost={'host':164},token_stages=[[2,0,9]])
    proof=dict(passed=True,all4531_native_scaled_rows_and_release_passed=True,actual_model_memory_qualified=False,MFU_qualified=False,actual_SFT_FLOPs_credited=0,
        frozen_rows=dict(selected_scaled_embedding_words_exact=24358656,original_parameter_object_released=True,freed_logical_bytes=2767757824,measured_requested_byte_decrease_after_CUDA_join=2767757824),
        checkpoint=previous['checkpoint_identity'],source_sha256=sources)
    extra=40*(2*1024*48384+4*(1024*48384//128))
    review=dict(control_plan='previous',embedding_operation='embedding',old_GPU2_sites=[4,6,7,8],new_GPU2_sites=[3,4,6,7,8],total_cache_sites=32,
        fixed_live_packet_bound=40,extra_record_bytes=extra,scratch_allowance_bytes=128*2**20,embedding_release_bytes=2767757824,
        baseline_peak_allocated_bytes=21405594112,external_KV_bytes=352321536,conditional_live_bytes=21405594112+352321536+extra-2767757824+128*2**20,GPU2_cap_bytes=22*2**30,actual_model_memory_qualified=False)
    refs={'previous':previous,'control':dict(passed=True,actual_packet_completion_GPU_execution_verified=True,
        all_original_per_update_finite_Adam_SHA_change_replica_and_gradient_file_checks_retained=True),'embedding':proof,'memory':review}
    monkeypatch.setattr(model,'reference',lambda ref:refs[ref]);monkeypatch.setattr(model.base,'sha',lambda path:'pin')
    projected=[]
    def validate(plan):projected.append(plan);assert plan['token_GPU_MLP']==list(model.OLD_GPU_MLP);return dict(_checkpoint_identity_verified=True)
    monkeypatch.setattr(model.parent,'validate_plan',validate)
    plan={**previous,'token_GPU_MLP':list(model.GPU_MLP),'row_cache_control_plan':'previous','row_cache_control_readout':'control','embedding_rows_operation':'embedding','row_cache_memory_review':'memory'}
    return plan,refs,projected


def test_admission_preserves_objective_optimizer_stages_and_all_original_caps(monkeypatch):
    plan,refs,projected=admitted(monkeypatch)
    assert model.validate_plan(plan)['_checkpoint_identity_verified'] and len(projected)==2
    assert projected[-1]['token_GPU_MLP']==list(model.OLD_GPU_MLP)
    for key,value in [('updates',3),('operation',{'targets':2028}),('cost',{'host':165}),('token_stages',[[2,0,10]]),('token_GPU_MLP',list(model.GPU_MLP)+[5])]:
        with pytest.raises(AssertionError):model.validate_plan({**plan,key:value})


def test_row_provenance_and_memory_fit_cannot_be_inferred_from_component_success(monkeypatch):
    plan,refs,_=admitted(monkeypatch)
    for field,value in [('fixed_live_packet_bound',39),('extra_record_bytes',1),('conditional_live_bytes',1),('actual_model_memory_qualified',True)]:
        original=deepcopy(refs['memory']);refs['memory'][field]=value
        with pytest.raises(AssertionError):model.validate_plan(plan)
        refs['memory']=original
    refs['embedding']['frozen_rows']['measured_requested_byte_decrease_after_CUDA_join']=0
    with pytest.raises(AssertionError):model.validate_plan(plan)
