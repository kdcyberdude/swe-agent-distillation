from copy import deepcopy
import inspect
import json

import pytest

from benchmarks.training_perf import large_sft_fresh_native_quality_worker as candidate


def test_every_native_training_cleanup_and_arithmetic_line_survives_the_explicit_seams():
    original=inspect.getsource(candidate.native.run);changed=candidate.source()
    for before,after in reversed(candidate.SEAMS):changed=changed.replace(after,before,1)
    assert changed==original
    assert candidate.source().index('_bounded_plan(plan)')<candidate.source().index('        import torch')
    assert candidate.worker.__globals__['attention_binding'] is candidate.native.attention_binding
    assert candidate.worker.__globals__['_seeded_initialize'] is candidate.seed.initialize
    assert candidate.worker.__globals__['_evaluate_quality'] is candidate.quality.evaluate
    assert "factory.init_policy is original.init_policy" in candidate.source()
    assert 'runtime.drain.drain_FSDP' in candidate.source() and "runtime.weights.cursor.index == 30" in candidate.source()
    assert not hasattr(candidate,'main')


def test_plan_stays_bounded_before_cuda_and_rejects_changed_objective_or_export_policy(monkeypatch,tmp_path):
    path=tmp_path/'pinned.json';path.write_text('{}');digest=candidate.base.sha(path)
    record=dict(path=str(path),sha256=digest)
    monkeypatch.setattr(candidate.quality,'load_fixture',lambda p:None)
    plan=dict(mode='pilot',attention='native',minimum_seconds=0,seed=7,updates=2,
        operation=dict(actual_tokens=[32140,32101,32212,32142,32078,32157],global_target_tokens=2027,learning_rate=1e-5,gradient_clip=1.),
        cost=dict(worker_seconds=1200,controller_seconds=1260,host_max_ram_gib=192,allocator_bytes={str(rank):22*2**30 for rank in range(6)}),
        model_export_policy='adapters_and_Adam_only_no_frozen_weights',source_sha256={str(path):digest},
        matched_initial_adapter_CPU_audit=record,quality_fixture=record)
    assert candidate.bounded_plan(plan) is plan
    long={**plan,'seed':11,'updates':13,'cost':{**plan['cost'],'worker_seconds':3300,'controller_seconds':3360}}
    assert candidate.bounded_plan(long) is long
    for key,value in (('seed',7.),('updates',20),('attention','optimized'),('minimum_seconds',600),('model_export_policy','full_model')):
        with pytest.raises(AssertionError):candidate.bounded_plan({**plan,key:value})
    bad=deepcopy(plan);bad['operation']['global_target_tokens']=2028
    with pytest.raises(AssertionError):candidate.bounded_plan(bad)
    bad=deepcopy(plan);bad['cost']['worker_seconds']=1201
    with pytest.raises(AssertionError):candidate.bounded_plan(bad)


def test_actual_initial_adapter_and_checkpoint_scalar_checks_cannot_be_skipped(monkeypatch,tmp_path):
    metadata=tmp_path/'metadata.json';metadata.write_text(json.dumps(dict(parameter_names=['original_order'])))
    seven='7'*64;eleven='1'*64;scalar='a'*64;calls=[]
    audit=dict(schema='large_sft_matched_initial_adapter_CPU_audit_v1',parameters=220,adapter_elements=43827200,
        seed7_all_six_actual_model_initial_adapters_match=True,seed11_CPU_repeated_bytes_exact=True,
        seed7_CPU_initial_adapter_sha256=seven,seed11_CPU_initial_adapter_sha256=eleven,
        metadata=dict(path=str(metadata),sha256=candidate.base.sha(metadata)))
    path=tmp_path/'audit.json';path.write_text(json.dumps(audit))
    record=dict(path=str(path),sha256=candidate.base.sha(path))
    def verify(scope):calls.append(scope['initial_digest']);return scalar
    monkeypatch.setattr(candidate.retained,'verify_scalars',verify)
    for seed,digest in ((7,seven),(11,eleven)):
        scope=dict(plan=dict(seed=seed,matched_initial_adapter_CPU_audit=record),initial_digest=digest,parameter_names=['original_order'])
        result=candidate.initialization(scope)
        assert result['seed']==seed and result['checkpoint_layer_scalar_sha256']==scalar
        assert result['all220_initial_adapter_bytes_match'] and result['all60_checkpoint_scalars_match']
        for key,value in (('initial_digest','wrong'),('parameter_names',['reordered'])):
            with pytest.raises(AssertionError):candidate.initialization({**scope,key:value})
    assert calls==[seven,eleven]
    metadata.write_text('{}')
    with pytest.raises(AssertionError):candidate.initialization(scope)
