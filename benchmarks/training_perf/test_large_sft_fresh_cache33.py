from copy import deepcopy
import pytest
from benchmarks.training_perf import large_sft_fresh_cache33_model as model,large_sft_fresh_cache33_readout as reader


def test_actual_execution_selectors_preserve_native_worker_observer_rows_and_weights():
    assert set(model.GPU_MLP)-set(model.parent.GPU_MLP)=={46,52} and len(model.GPU_MLP)==33
    assert model.SELECTED is model.parent.SELECTED and model.RESIDENT_BYTES==2312110080
    assert model.execute.__globals__['GPU_MLP']==model.schedule.GPU_MLP==model.GPU_MLP
    assert model.execute_native.__globals__['execute'] is model.execute
    assert model.make_native.__globals__['execute_native'] is model.execute_native
    assert model.native_execution.__globals__['native_execution'] is model.make_native
    assert model.make_execution.__globals__['native_execution'] is model.native_execution
    assert model.native_execution.__code__ is model.parent.native_execution.__code__
    assert model.make_execution.__code__ is model.parent.make_execution.__code__
    assert model.worker.__code__ is model.parent.worker.__code__
    assert model.worker.__globals__=={**model.parent.worker.__globals__,'_make_execution':model.make_execution,'schedule':model.schedule}
    assert model.owned_rank.__globals__['_worker'] is model.worker
    assert model.bound_rank.__globals__['owned_rank'] is model.owned_rank
    assert model.bound_outer.__globals__['bound_rank'] is model.bound_rank
    assert model.rank_main.__globals__['bound_outer'] is model.bound_outer
    assert model.main.__globals__['rank_main'] is model.rank_main


def test_deep_reader_uses_both_new_selectors_and_keeps_all18_and880_comparisons():
    assert reader.validate_results.__code__ is reader.parent.validate_results.__code__
    assert reader.validate_results.__globals__['legacy'].GPU_MLP==reader.legacy.schedule.GPU_MLP==model.GPU_MLP
    assert reader.validate_results.__globals__['model'].validate_plan is reader.closed_validate
    assert reader.read_model.__globals__['validate_results'] is reader.validate_results
    assert reader.read_async.__globals__['read_model'] is reader.read_model
    assert reader.read_completion.__globals__['read_async'] is reader.read_async
    assert reader.read_reuse.__globals__['read_completion'] is reader.read_completion
    source=reader.source()
    assert 'len(gradients)==18' in source and "==880" in source and "'total_cache_sites':33" in source
    assert reader.read_reuse.__globals__['model'].SELECTED is model.parent.SELECTED


def admitted(monkeypatch):
    previous=dict(token_GPU_MLP=list(model.parent.GPU_MLP),updates=2,operation={'targets':2027},
        cost=dict(worker_seconds=720,controller_seconds=780,host_max_ram_gib=164),
        token_stages=[[2,0,9],[0,9,21],[3,21,29],[1,29,41],[4,41,48],[5,48,60]],
        effective_allocator_caps_bytes={str(rank):(28 if rank in (0,1,5) else 22)*2**30 for rank in range(6)})
    candidates=[]
    for rank,layer in model.ADDED.items():
        slots={4:35,5:32}[rank];extra=slots*(2*1024*48384+4*(1024*48384//128))
        baseline={4:19206204928,5:23469490176}[rank];external={4:603979776,5:536870912}[rank]
        candidates.append(dict(rank=rank,proposed_layer=layer,slots=slots,worst_all_escape_additional_record_bytes=extra,
            baseline_peak_allocated_bytes=baseline,external_KV_bytes=external,scratch_allowance_bytes=128*2**20,
            original_margin_bytes=32*2**20,conditional_live_bytes=baseline+external+extra+128*2**20,
            original_cap_bytes=previous['effective_allocator_caps_bytes'][str(rank)],conditional_worst_record_bound_fits=True,
            actual_model_memory_admitted=False,reservation_and_fragmentation_qualified=False))
    refs={'previous':previous,'control':dict(passed=True,all18_owned_gradient_words_exact=True,all880_endpoint_words_exact=True,
        actual_packet_completion_GPU_execution_verified=True,total_cache_sites=31),'memory':dict(candidates=candidates,GPU2_retry_admitted=False)}
    monkeypatch.setattr(model,'reference',lambda ref:refs[ref]);calls=[]
    def validate(plan):
        assert plan['token_GPU_MLP']==list(model.parent.GPU_MLP);calls.append(plan);return dict(_checkpoint_identity_verified=True)
    monkeypatch.setattr(model.parent,'validate_plan',validate)
    plan={**previous,'token_GPU_MLP':list(model.GPU_MLP),'cache33_control_plan':'previous','cache33_control_readout':'control','cache33_memory_review':'memory'}
    return plan,refs,calls


def test_plan_projects_only_cache_change_and_rejects_objective_cap_or_schedule_drift(monkeypatch):
    plan,refs,calls=admitted(monkeypatch);assert model.validate_plan(plan)['_checkpoint_identity_verified'] and len(calls)==2
    for key,value in [('updates',3),('operation',{'targets':2028}),('cost',dict(worker_seconds=721)),
        ('token_stages',[[2,0,10]]),('effective_allocator_caps_bytes',{'4':23*2**30}),('token_GPU_MLP',list(model.GPU_MLP)+[20])]:
        with pytest.raises(AssertionError):model.validate_plan({**plan,key:value})


def test_conditional_memory_bound_does_not_admit_fragmentation_or_GPU2_retry(monkeypatch):
    plan,refs,_=admitted(monkeypatch)
    for field,value in [('slots',34),('worst_all_escape_additional_record_bytes',1),('conditional_live_bytes',1),
        ('original_cap_bytes',23*2**30),('actual_model_memory_admitted',True),('reservation_and_fragmentation_qualified',True)]:
        original=deepcopy(refs['memory']);refs['memory']['candidates'][0][field]=value
        with pytest.raises(AssertionError):model.validate_plan(plan)
        refs['memory']=original
    refs['memory']['GPU2_retry_admitted']=True
    with pytest.raises(AssertionError):model.validate_plan(plan)
