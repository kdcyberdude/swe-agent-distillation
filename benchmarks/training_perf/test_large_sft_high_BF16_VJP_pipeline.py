from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_high_BF16_VJP_pipeline as m


def test_only_owner_binding_changes_update_source_and_preserves_high_forward(monkeypatch):
    assert m.source().replace(m.AFTER,m.BEFORE,1)==m.parent.parent.parent.source()
    assert m._worker.__globals__['layers'].Stage is m.parent.Stage
    assert m._worker.__globals__['_vjp_binding'] is m.binding
    assert m._worker.__globals__['_record_stage_profile'] is m.record_profile
    assert m.rank_main.__globals__['_worker'] is m._worker
    assert m._main.__globals__['validate_plan'] is m.validate_plan
    owner=object();policy=object();token=object();seen=[]
    def binding(policy_arg,weights,*,rank,enabled):
        assert policy_arg is policy and weights.backend.owner is owner and not weights.failed
        seen.append((rank,enabled));return token
    monkeypatch.setattr(m.vjp,'binding',binding)
    assert m.binding(dict(owner=owner,policy=policy,rank=3)) is token and seen==[(3,True)]


def test_each_update_requires_exact_shape_owner_dispatch_and_final_restoration():
    plan=dict(token_stages=[(2,0,9),(0,9,20),(3,20,29),(1,29,41),(4,41,48),(5,48,60)])
    results=[]
    for rank in range(6):
        count={2:3648,3:3648,4:3072}.get(rank,0)
        common=dict(rank=rank,restored=False,input_dtype='original_BF16',accumulator_dtype='FP32',tile=[64,128,32])
        results.append(dict(selective_VJP_dispatch_by_update=[dict(common,repetition=rep,fast_calls=count*(rep+1)) for rep in range(3)],
            selective_BF16_FP32_VJP=dict(common,fast_calls=count*3,restored=True)))
    assert [r['selected_calls_per_update'] for r in m.check_dispatch(plan,results)]==[0,0,3648,3648,3072,0]
    results[3]['selective_VJP_dispatch_by_update'][1]['fast_calls']-=1
    with pytest.raises(AssertionError):m.check_dispatch(plan,results)
    results[3]['selective_VJP_dispatch_by_update'][1]['fast_calls']+=1
    results[4]['selective_BF16_FP32_VJP']['restored']=False
    with pytest.raises(AssertionError):m.check_dispatch(plan,results)
