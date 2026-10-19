import pytest

from benchmarks.training_perf import large_sft_global47_pipeline as m


def test_execution_and_worker_change_only_cache_selection_and_root_binding():
    assert m.make_execution.__code__ is m.parent.make_execution.__code__
    assert m.make_execution.__globals__['training'] is m.parent.make_execution.__globals__['training']
    assert m.make_execution.__globals__['GPU_MLP']==m.GPU_MLP
    assert m._worker.__code__ is m.parent._worker.__code__
    assert m._worker.__globals__['_resident'] is m.parent._worker.__globals__['_resident']
    assert m.rank_main.__code__ is m.parent.rank_main.__code__
    assert m.rank_main.__globals__['anchors'] is m.placement
    assert m._native_validate.__globals__['schedule'].GPU_MLP==m.GPU_MLP
    assert m._host_validate.__globals__['_validate'] is m._native_validate


@pytest.mark.parametrize('changed',[
    dict(updates=3),dict(cost={'host_max_ram_gib':208}),dict(attention='different'),dict(new_unapproved_setting=True),
    dict(token_GPU_MLP=list(m.native.GPU_MLP)),
])
def test_plan_rejects_other_recipe_changes_before_stage_or_GPU_admission(monkeypatch,changed):
    previous=dict(updates=2,cost={'host_max_ram_gib':164},attention='native_pack',token_GPU_MLP=list(m.native.GPU_MLP))
    monkeypatch.setattr(m.native,'reference',lambda ref:previous)
    monkeypatch.setattr(m.parent,'validate_plan',lambda p:p)
    plan={**previous,'token_GPU_MLP':list(m.GPU_MLP),'global47_control_plan':{},**changed}
    with pytest.raises(AssertionError):m.validate_plan(plan)
