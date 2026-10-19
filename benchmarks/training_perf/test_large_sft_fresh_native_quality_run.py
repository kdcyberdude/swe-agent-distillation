import json
from pathlib import Path
import uuid

import pytest

from benchmarks.training_perf import large_sft_fresh_native_quality_run as runner


def test_controller_and_teardown_keep_original_limits_and_exact_new_entrypoint():
    assert runner.controller.__code__ is runner.base.controller.__code__
    assert runner.controller.__globals__['validate_plan'] is runner.validate_plan
    assert runner.controller.__globals__['ENTRY']==Path(runner.__file__).absolute()
    assert runner.cleanup_ranks.__code__ is runner.fresh.cleanup_ranks.__code__
    assert runner.cleanup_ranks.__globals__['__file__']==runner.__file__


def test_fresh_native_admission_requires_pinned_identity_cost_review_and_closed_candidate(monkeypatch,tmp_path):
    records={};sources={}
    def reference(name,value):
        path=tmp_path/name;path.write_text(json.dumps(value));digest=runner.base.sha(path)
        records[str(path)]=value;sources[str(path)]=digest
        return dict(path=str(path),sha256=digest)
    targets=(436,1396,47,44,40,64);tokens=(32140,32101,32212,32142,32078,32157)
    fixture=reference('train.json',dict(model='31b',context_cap=32768,global_target_tokens=2027,
        examples=[dict(input_ids=[0]*total,loss_start=total-target) for total,target in zip(tokens,targets)]))
    decision=reference('decision.json',dict(user_answer=runner.fresh.protocol.ANSWER,
        prospective_policy=dict.fromkeys(runner.fresh.protocol.POLICY_KEYS,True)))
    native_path=runner.base.ROOT/'grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v1.py'
    sources[str(native_path)]=runner.base.sha(native_path)
    metadata=reference('metadata.json',{})
    audit=reference('audit.json',dict(native_initializer=dict(path=str(native_path),sha256=sources[str(native_path)]),metadata=metadata))
    candidate=reference('closed.json',dict(passed=True,full_model_memory_admitted_for_this_short_run=True))
    review_value=dict(schema='large_sft_fresh_native_quality_cost_review_v1',job_label='native_control',seed=7,measured_updates=2,
        worker_seconds=1200,controller_seconds=1260,queue_seconds=1290,host_GiB=192,Torch_allocator_GiB_each=22,queue_GPU_cap_GiB_each=24,exclusive_GPUs=list(range(6)),
        admit_one_original_native_control=True,original_training_arithmetic_unchanged=True,
        why_cheaper_evidence_is_insufficient='Operation and initialization proofs do not establish native trained held-out quality.',closed_candidate_control=candidate)
    review=reference('cost.json',review_value)
    plan=dict(job_label='native_control',queue_directory=str(tmp_path/'jobs/native_control'),artifact_directory=str(tmp_path/'outputs/native_control'),
        updates=2,native_default_allocator=True,seed=7,root_admission=dict(admitted=True,attempt_id=uuid.uuid4().hex),
        inputs=fixture['path'],fresh_fixture=fixture,quality_qualification_user_decision=decision,matched_initial_adapter_CPU_audit=audit,
        native_quality_cost_review=review,source_sha256=sources,operation=dict(actual_tokens=list(tokens)),
        checkpoint_identity={},expected_checkpoint_layer_scalar_sha256='995836889d863ebc75fdbbceb759b611aeadc9e3799a72c6a5b29015719fe180',
        cost=dict(worker_seconds=1200,controller_seconds=1260,host_max_ram_gib=192,allocator_bytes={str(rank):22*2**30 for rank in range(6)}))
    monkeypatch.setattr(runner.worker,'bounded_plan',lambda p:p)
    monkeypatch.setattr(runner.fresh,'reference',lambda r:records[r['path']])
    checked=[];monkeypatch.setattr(runner.fresh.parent.parent.diagnostics,'verify_checkpoint',lambda p:checked.append(p))
    assert runner.validate_plan(plan) is plan and checked==[{}]
    for key,value in (('native_default_allocator',False),('updates',12)):
        with pytest.raises(AssertionError):runner.validate_plan({**plan,key:value})
    for key,value in (('exclusive_GPUs',[2]),('admit_one_original_native_control',False),('why_cheaper_evidence_is_insufficient','')):
        saved=review_value[key];review_value[key]=value
        with pytest.raises(AssertionError):runner.validate_plan(plan)
        review_value[key]=saved
    records[candidate['path']]['passed']=False
    with pytest.raises(AssertionError):runner.validate_plan(plan)
