from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_current_deferred_pipeline as candidate


def test_model_worker_math_transport_and_nested_bindings_restore_without_CUDA():
    import torch
    assert candidate._worker.__code__ is candidate.parent._worker.__code__
    assert candidate._worker.__globals__['_resident'] is candidate.parent._worker.__globals__['_resident']
    assert candidate._worker.__globals__['schedule'] is candidate.parent._worker.__globals__['schedule']
    assert candidate.rank_main.__globals__['anchors'].binding is candidate.root_binding
    assert candidate._host_validate.__globals__['_validate'] is candidate._native_validate
    cls=candidate.deferred.roots.cache.Cache;put=cls.put;initialized=torch.cuda.is_initialized()
    with candidate.root_binding(debug=False) as proof:
        assert cls.put is not put and candidate.deferred.ACTIVE is not None
    assert cls.put is put and candidate.deferred.ACTIVE is None and proof['restored']
    assert proof['current_deferred_MLP']['all_groups_and_flags_released']
    with pytest.raises(RuntimeError):
        with candidate.root_binding(debug=False):raise RuntimeError('worker failed')
    assert cls.put is put and candidate.deferred.ACTIVE is None and torch.cuda.is_initialized()==initialized


def test_plan_rejects_cache_count_caps_seed_and_update_changes_before_stage_admission(monkeypatch):
    previous=dict(updates=2,seed=7,cost=dict(host_max_ram_gib=164),token_GPU_MLP=list(candidate.native.GPU_MLP))
    monkeypatch.setattr(candidate.native,'reference',lambda record:previous)
    monkeypatch.setattr(candidate.parent,'validate_plan',lambda plan:plan)
    for change in (dict(updates=3),dict(seed=11),dict(cost=dict(host_max_ram_gib=208)),
        dict(token_GPU_MLP=[*candidate.native.GPU_MLP,47]),dict(unapproved_setting=True)):
        plan={**previous,'current_deferred_control_plan':{},**change}
        with pytest.raises(AssertionError):candidate.validate_plan(plan)


def test_only_input_stage_compacts_and_requested_byte_guard_precedes_execution(monkeypatch):
    calls=[];head=SimpleNamespace(shape=(262144,5376),requires_grad=False)
    policy=SimpleNamespace(lm_head=SimpleNamespace(weight=head),text_model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=head)))
    sentinel=object();monkeypatch.setattr(candidate.parent,'make_execution',lambda scope:calls.append('execution') or sentinel)
    monkeypatch.setattr(candidate.rows,'tokens',lambda examples:[0,7])
    proof=dict(measured_requested_byte_decrease_after_CUDA_join=100,freed_logical_bytes=100,selected_scaled_embedding_words_exact=2*5376)
    def install(*args):calls.append('compact');return dict(proof)
    monkeypatch.setattr(candidate.rows,'install',install)
    torch=SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda:calls.append('release_inactive_pages')))
    scope=dict(policy=policy,torch=torch,stage_index=0,rank=2,examples=[],report={})
    assert candidate.make_execution(scope) is sentinel
    assert calls==['compact','release_inactive_pages','execution'] and 'frozen_input_embedding_rows' in scope['report']
    proof['measured_requested_byte_decrease_after_CUDA_join']=99;calls.clear()
    with pytest.raises(AssertionError):candidate.make_execution(scope)
    assert calls==['compact']
    calls.clear();scope.update(stage_index=5,rank=5,report={})
    assert candidate.make_execution(scope) is sentinel and calls==['execution']
    assert scope['report']['full_tied_LM_head_shape']==[262144,5376]
