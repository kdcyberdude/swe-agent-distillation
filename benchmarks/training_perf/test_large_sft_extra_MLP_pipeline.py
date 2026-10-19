import pytest

from benchmarks.training_perf import large_sft_extra_MLP_pipeline as candidate


def test_only_three_cache_sites_change_with_native_worker_and_transport():
    assert set(candidate.GPU_MLP)-set(candidate.native.GPU_MLP)=={33,47,52}
    assert set(candidate.native.GPU_MLP)<=set(candidate.GPU_MLP)
    assert candidate.make_execution.__code__ is candidate.parent.make_execution.__code__
    assert candidate.make_execution.__globals__['training'] is candidate.parent.make_execution.__globals__['training']
    assert candidate.make_execution.__globals__['GPU_MLP']==candidate.GPU_MLP
    assert candidate._worker.__code__ is candidate.parent._worker.__code__
    assert candidate._worker.__globals__['schedule'].STAGES==candidate.native.STAGES
    assert candidate.rank_main.__globals__['anchors'] is candidate.placement
    assert candidate._host_validate.__globals__['_validate'] is candidate._native_validate
    assert '(cached,local,global_scopes)==(612,900,180)' in candidate.validator_source()


def test_recipe_and_cap_changes_rejected_before_memory_admission(monkeypatch):
    previous=dict(updates=2,cost={'host_max_ram_gib':164},attention='native_pack',token_GPU_MLP=list(candidate.native.GPU_MLP))
    monkeypatch.setattr(candidate.native,'reference',lambda ref:previous)
    monkeypatch.setattr(candidate.parent,'validate_plan',lambda plan:plan)
    for changed in (dict(updates=3),dict(cost={'host_max_ram_gib':208}),dict(attention='other'),dict(new_setting=True),dict(token_GPU_MLP=list(candidate.native.GPU_MLP))):
        plan={**previous,'token_GPU_MLP':list(candidate.GPU_MLP),'extra_cache_control_plan':{},**changed}
        with pytest.raises(AssertionError):candidate.validate_plan(plan)
