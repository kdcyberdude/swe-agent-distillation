import ast

import pytest

from benchmarks.training_perf import large_sft_marlin_margin_pipeline as worker


def test_only_apply_binding_and_warmup_numerical_gate_change_native31_worker():
    changed=worker.source();original=worker.parent.source()
    for before,after in reversed(worker.SEAMS):
        assert changed.count(after)==1
        changed=changed.replace(after,before,1)
    assert changed==original
    tree=ast.parse(worker.source())
    aliases=[name.asname for node in ast.walk(tree) if isinstance(node,ast.ImportFrom)
        and node.module=='vllm.model_executor.layers.quantization.utils' for name in node.names if name.name=='marlin_utils']
    assert aliases==['marlin']
    assert worker._scope['schedule'] is worker.parent._scope['schedule']
    assert worker._scope['_resident'] is worker.parent._scope['_resident']
    assert worker._scope['_SM_margin'] is worker.margin


def test_launcher_and_readout_use_new_validators_and_same_original_owner():
    assert worker.main.__globals__['rank_main'] is worker.rank_main
    assert worker.main.__globals__['validate_plan'] is worker.validate_plan
    assert worker.rank_main.__globals__['_worker'] is worker._worker
    assert worker._readout.__globals__['validate_results'] is worker.validate_results
    assert worker.main.__globals__['__file__']==worker.__file__


@pytest.mark.parametrize('field,value',(('cost',{'host_max_ram_gib':165}),('updates',3),
    ('token_stages',[[3,0,60]]),('operation',{'learning_rate':.001})))
def test_no_resource_or_training_recipe_changes_pass_before_operation_proof(monkeypatch,field,value):
    control=dict(cost={'host_max_ram_gib':164},updates=2,token_stages=[[2,0,9]],operation={'learning_rate':.00001})
    monkeypatch.setattr(worker.parent,'reference',lambda record:control)
    plan={**control,'SM_margin_control_plan':{},'SM_margin_operation':{},field:value}
    with pytest.raises(AssertionError,match='Unapproved recipe or resource change'):worker.validate_plan(plan)


def valid_plan(monkeypatch):
    control=dict(updates=2,job_label='old',artifact_directory='/tmp/old')
    proof=dict(all42_fixed_FP64_and_semantic_cases_passed=True,missing_group_geometries_cost_passed=True,
        tested_adapter_source_sha256='hash',tested_binding_geometry_CPP_sha256='hash',
        tested_adapter_library_sha256='hash',tested_vllm_library_sha256='hash',adapter_library='adapter.so',vllm_library='vllm.so')
    control_ref=object()
    monkeypatch.setattr(worker.parent,'reference',lambda record:control if record is control_ref else proof)
    monkeypatch.setattr(worker.base,'sha',lambda path:'hash')
    return {**control,'job_label':'new','artifact_directory':'/tmp/new','SM_margin_control_plan':control_ref,'SM_margin_operation':{}}


def test_verified_checkpoint_identity_is_forwarded_to_actual_rank_worker(monkeypatch):
    plan=valid_plan(monkeypatch);verified=object();received=[]
    monkeypatch.setattr(worker.parent,'validate_plan',lambda core:received.append(core) or {**core,'_checkpoint_identity_verified':verified})
    result=worker.validate_plan(plan)
    assert result['_checkpoint_identity_verified'] is verified
    assert received==[worker.core_plan(plan)] and worker.EXTRA.isdisjoint(received[0])


def test_artifact_directory_must_match_new_label_before_delegation(monkeypatch):
    plan=valid_plan(monkeypatch);plan['artifact_directory']='/tmp/old'
    monkeypatch.setattr(worker.parent,'validate_plan',lambda core:pytest.fail('Mismatched artifact directory delegated'))
    with pytest.raises(AssertionError,match='Per-run artifact directory required'):worker.validate_plan(plan)
