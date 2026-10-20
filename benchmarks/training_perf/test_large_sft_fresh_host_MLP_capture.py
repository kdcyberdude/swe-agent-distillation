from types import SimpleNamespace
import pytest
from benchmarks.training_perf import large_sft_fresh_host_MLP_capture as model
from benchmarks.training_perf import large_sft_fresh_host_MLP_capture_readout as reader


def test_only_first_existing_raw_host_MLP_packet_is_captured_and_original_put_always_runs(monkeypatch):
    model.STATE.update(records={});calls=[]
    def original(state,start,fields):calls.append('original');return 'same'
    def capture(state,start,fields):calls.append(('capture',state.root_index));model.STATE['records'][state.root_index]={}
    monkeypatch.setattr(model,'capture',capture)
    try:
        state=SimpleNamespace(device=SimpleNamespace(index=2),root_index=0,document=0)
        assert model.put(original,state,0,{})=='same';model.put(original,state,0,{})
        for name,value in [('document',1),('root_index',4)]:
            other=SimpleNamespace(**{**vars(state),name:value});model.put(original,other,0,{})
        assert calls==['original',('capture',0),'original','original','original']
    finally:model.STATE.clear()


def test_training_worker_and_all_deep_diagnostic_checks_remain_identical():
    assert model.worker is model.parent.worker
    assert model.owned_rank.__globals__['_worker'] is model.parent.worker
    assert model.owned_rank.__globals__['anchors'].binding is model.binding
    assert model.bound_rank.__globals__['owned_rank'] is model.owned_rank
    assert model.bound_outer.__globals__['bound_rank'] is model.bound_rank
    assert model.outer.__globals__['bound_outer'] is model.bound_outer
    assert reader.validate_results.__code__ is reader.parent.validate_results.__code__
    assert reader.validate_results.__globals__['model'].validate_plan is reader.closed_validate
    assert reader.closed_validate.__globals__['parent'].validate_plan is reader.parent.closed_validate


def test_capture_admission_rejects_math_and_resource_changes(monkeypatch):
    previous=dict(operation={'targets':2027},updates=2,cost={'host':164})
    refs={'previous':previous,'control':dict(passed=True,all_original_per_update_finite_Adam_SHA_change_replica_and_gradient_file_checks_retained=True)}
    monkeypatch.setattr(model.parent.pilot.parent.parent.parent,'reference',lambda ref:refs[ref])
    monkeypatch.setattr(model.parent,'validate_plan',lambda plan:dict(_checkpoint_identity_verified=True))
    plan={**previous,'host_MLP_control_plan':'previous','host_MLP_control_readout':'control'}
    assert model.validate_plan(plan)['_checkpoint_identity_verified']
    for key,value in [('operation',{'targets':2028}),('updates',3),('cost',{'host':165})]:
        with pytest.raises(AssertionError):model.validate_plan({**plan,key:value})
