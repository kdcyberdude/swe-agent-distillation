from types import SimpleNamespace
import pytest
from benchmarks.training_perf import large_sft_fresh_GPU4_down_capture as candidate


def test_capture_only_wraps_the_unchanged_two_card_updates_and_weight_lifetimes():
    parent=candidate.pilot
    assert candidate.Cache.__bases__==(parent.Cache,)
    assert candidate.worker.__code__ is parent.worker.__code__
    for key,value in parent.worker.__globals__.items():
        if key not in ('_resident','_make_execution','_record_stage_profile'):
            assert candidate.worker.__globals__[key] is value
    assert candidate.worker.__globals__['_resident'].binding is candidate.weights
    assert candidate.native_binding.__wrapped__.__code__ is parent.native_binding.__wrapped__.__code__
    assert candidate.weights.__wrapped__.__code__ is parent.weights.__wrapped__.__code__
    assert candidate.bound_rank.__code__ is parent.bound_rank.__code__
    assert len(candidate.STEMS)==7 and all(name.endswith('.mlp.down_proj') for name in candidate.STEMS)


def test_all_seven_actual_warm_inputs_required_and_measured_capture_forbidden(monkeypatch):
    monkeypatch.setitem(candidate.pilot.worker.__globals__,'_record_stage_profile',lambda _:None)
    report={};cache=SimpleNamespace(captured={},capture_open=True)
    scope=dict(report=report,repetition=0,rank=4,weight_cache=cache)
    with pytest.raises(AssertionError):candidate.record_profile(scope)
    cache.captured=dict.fromkeys(candidate.STEMS,{'actual':True});candidate.record_profile(scope)
    assert not cache.capture_open and report['actual_GPU4_down_VJP_inputs']['reset_warmup_only']
    assert not report['actual_GPU4_down_VJP_inputs']['measured_update_capture']
    scope['repetition']=1;candidate.record_profile(scope)
    cache.capture_open=True
    with pytest.raises(AssertionError):candidate.record_profile(scope)


def test_other_ranks_cannot_claim_gpu4_down_captures(monkeypatch):
    monkeypatch.setitem(candidate.pilot.worker.__globals__,'_record_stage_profile',lambda _:None)
    cache=SimpleNamespace(captured={},capture_open=True);scope=dict(report={},repetition=0,rank=0,weight_cache=cache)
    candidate.record_profile(scope)
    assert scope['report']['actual_GPU4_down_VJP_inputs']['cases']==[]
    cache.captured={'foreign':{}};cache.capture_open=True
    with pytest.raises(AssertionError):candidate.record_profile(scope)


def test_capture_admission_rejects_training_recipe_or_bound_changes(monkeypatch):
    previous=dict(mode='pilot',updates=2,operation={'targets':2027},cost={'host':164},schema='old')
    control=dict(passed=True,all_three_actual_updates_finite_and_identical_across_ranks=True)
    references={'plan':previous,'proof':control}
    monkeypatch.setattr(candidate.pilot.parent.parent.parent,'reference',lambda record:references[record])
    monkeypatch.setattr(candidate.pilot,'validate_plan',lambda plan:{**plan,'_checkpoint_identity_verified':True})
    plan=dict(**previous,GPU24_VJP_control_plan='plan',GPU24_VJP_control_readout='proof',capture_actual_GPU4_down_VJP_incomings=True)
    assert candidate.validate_plan(plan)['_checkpoint_identity_verified']
    for key,value in [('updates',3),('operation',{'targets':2028}),('cost',{'host':192})]:
        with pytest.raises(AssertionError):candidate.validate_plan({**plan,key:value})
