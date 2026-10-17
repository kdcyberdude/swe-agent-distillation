import ast
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_lossless_MLP_pipeline as candidate


def test_actual_worker_and_validator_use_actual_geometry_and_keep_parent_modules_unchanged():
    source=candidate.worker_source()
    for before,after,count in reversed(candidate.ALLOCATOR_SEAMS):
        assert count==1 and source.count(after)==1;source=source.replace(after,before,1)
    assert source==candidate.parent.source()
    assert candidate.rank_main.__globals__['schedule'].GPU_MLP==candidate.GPU_MLP
    assert candidate.rank_main.__globals__['layers'].Stage is candidate.compressed.Stage
    assert candidate._geometry.validate_plan.__code__ is candidate._original.validate_plan.__code__
    assert candidate._geometry.validate_plan.__globals__['schedule'].GPU_MLP==candidate.GPU_MLP
    assert candidate._original.schedule.GPU_MLP!=candidate.GPU_MLP
    assert candidate.main.__globals__['rank_main'] is candidate.rank_main
    assert candidate.main.__globals__['validate_plan'] is candidate.validate_plan


def test_compressed_work_audit_keeps_all_other_original_gates():
    source=candidate.audit_source()
    source=source.replace("                    assert cache['closed'] and cache['copy_events']==64\n"
        "                    check_storage(cache,layer['index'] in schedule.GPU_MLP)",
        "                    assert cache['closed'] and cache['raw_BF16'] and cache['copy_events']==64",1)
    source=source.replace("                    assert cache['GPU_MLP_capacity_bytes']==0",
        "                    assert cache['GPU_MLP_capacity_bytes']==(32212*48384*2 if GPU_MLP else 0)",1)
    assert source==candidate.parent._audit_source


def test_actual_composed_allocator_call_tightens_4090_caps_without_raising_original_limits():
    function=ast.parse(candidate.worker_source()).body[0]
    statements=[]
    for statement in function.body:
        if isinstance(statement,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('cap','effective_cap') for t in statement.targets):
            statements.append(statement)
        if isinstance(statement,ast.Expr) and isinstance(statement.value,ast.Call) and isinstance(statement.value.func,ast.Attribute) \
                and statement.value.func.attr=='set_per_process_memory_fraction':statements.append(statement)
    assert len(statements)==3
    code=compile(ast.fix_missing_locations(ast.Module(body=statements,type_ignores=[])),'real allocator calls','exec')
    for rank in range(6):
        calls=[];total=(32 if rank in (0,1,5) else 24)*2**30
        scope=dict(rank=rank,props=SimpleNamespace(total_memory=total),
            torch=SimpleNamespace(cuda=SimpleNamespace(set_per_process_memory_fraction=lambda fraction,device:calls.append((fraction,device)))))
        exec(code,scope)
        assert scope['cap']==(28 if rank in (0,1,5) else 23)*2**30
        assert scope['effective_cap']==(28 if rank in (0,1,5) else 22)*2**30
        assert calls==[(scope['effective_cap']/total,rank)]


def test_actual_storage_policy_rejects_missing_decode_leaks_and_changed_arithmetic():
    cache=dict(lossless_GPU_MLP=True,raw_host_BF16=True,raw_BF16=False,floating_point_cache_arithmetic_changed=False,
        MLP_codec_encodes=32,MLP_codec_decodes=32,GPU_MLP_encoded_remaining_bytes=0,GPU_MLP_encoded_remaining_blocks=0,
        peak_GPU_MLP_encoded_bytes=2393108768,total_tokens=32212)
    candidate.check_storage(cache,True)
    for key,value in [('MLP_codec_decodes',31),('GPU_MLP_encoded_remaining_blocks',1),
        ('floating_point_cache_arithmetic_changed',True),('peak_GPU_MLP_encoded_bytes',4*2**30)]:
        with pytest.raises(AssertionError):candidate.check_storage({**cache,key:value},True)
    with pytest.raises(AssertionError):candidate.check_storage(cache,False)


@pytest.mark.parametrize('change',[None,'old_cache_placement','changed_norm','changed_RAM_cap','wrong_reference','missing_cache_proof'])
def test_real_nested_validator_checks_actual_new_geometry_and_every_existing_parent_contract(monkeypatch,change):
    base=candidate.base;pin=lambda path:dict(path=path,sha256='pin')
    monkeypatch.setattr(base,'sha',lambda path:'pin')
    monkeypatch.setattr(base,'validate_plan',lambda plan:plan)
    monkeypatch.setitem(candidate._diagnostics.validate_plan.__globals__,'verify_checkpoint',lambda record:dict(verified=True))
    evidence={
        'operations':dict(admitted=True,all_required_operation_jobs_closed=True,source_sha256={'operation.py':'operation'}),
        'canonical':dict(admitted=True,all6_canonical_decoder_jobs_closed=True,
            checkpoint_layer_scalar_sha256='scales',source_sha256={'operation.py':'operation'}),
        'decision':dict(schema='large_sft_quality_qualification_user_decision_v1',user_answer=candidate.parent.ANSWER,
            historical_failed_gates_not_rewritten=True,prospective_policy=dict.fromkeys(candidate.parent.POLICY_KEYS,True)),
        'cache':dict(admitted=True,both_architectures_closed=True,all_native_output_input_and12LoRA_bytes=True,
            all12_cache_scopes_closed=True,checkpoint_layer_scalar_sha256='scales',source_sha256={'compressed.py':'compressed'}),
        'baseline':dict(passed=True,all3_actual_updates_finite_and_identical_across_ranks=True,records=dict(job='baseline job')),
    }
    monkeypatch.setattr(base,'read',lambda path:evidence[path])
    plan=dict(mode='pilot',updates=2,norm_native_reductions=False,
        token_stages=[list(row) for row in candidate._schedule.STAGES],token_GPU_MLP=list(candidate.GPU_MLP),
        token_pipeline_operation_admission=pin('operations'),source_sha256={'operation.py':'operation','compressed.py':'compressed'},
        reference_gradient_norms=[2.,2.,3.],first_gradient_reference=2.2446584701538086,cost=dict(host_max_ram_gib=208),
        diagnostic_worker_version=2,checkpoint_identity=dict(path=str(base.ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors')),
        canonical_checkpoint_layer_scalars=True,canonical_decoder_admission=pin('canonical'),expected_checkpoint_layer_scalar_sha256='scales',
        quality_qualification_user_decision=pin('decision'),trajectory_diagnostics_only=True,lossless_GPU_MLP=True,
        effective_allocator_caps_bytes={str(rank):(28 if rank in (0,1,5) else 22)*2**30 for rank in range(6)},
        lossless_MLP_stage_admission=pin('cache'),prospective_pipeline_pilot_acceptance=pin('baseline'),baseline_pipeline_job='baseline job')
    if change=='old_cache_placement':plan['token_GPU_MLP']=list(candidate._original.schedule.GPU_MLP)
    elif change=='changed_norm':plan['norm_native_reductions']=True
    elif change=='changed_RAM_cap':plan['cost']['host_max_ram_gib']=209
    elif change=='wrong_reference':plan['first_gradient_reference']=7.
    elif change=='missing_cache_proof':evidence['cache']['both_architectures_closed']=False
    if change is None:
        checked=candidate.validate_plan(plan)
        assert checked['token_GPU_MLP']==list(candidate.GPU_MLP) and checked['_checkpoint_identity_verified']==dict(verified=True)
    else:
        with pytest.raises(AssertionError):candidate.validate_plan(plan)
