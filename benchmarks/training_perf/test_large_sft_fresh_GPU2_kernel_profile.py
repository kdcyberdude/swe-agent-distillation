from contextlib import nullcontext
from types import SimpleNamespace
import pytest
from benchmarks.training_perf import large_sft_fresh_GPU2_kernel_profile as model
from benchmarks.training_perf import large_sft_fresh_GPU2_kernel_profile_readout as reader


def test_actual_execution_binding_preserves_every_original_training_operation(monkeypatch):
    assert model.worker.__code__ is model.parent.worker.__code__
    expected={**model.parent.worker.__globals__,'_make_execution':model.make_execution,'_record_stage_profile':model.record_profile}
    assert model.worker.__globals__==expected
    assert model.owned_rank.__globals__['_worker'] is model.worker
    assert model.bound_rank.__globals__['owned_rank'] is model.owned_rank
    assert model.bound_outer.__globals__['bound_rank'] is model.bound_rank
    assert model.outer.__globals__['bound_outer'] is model.bound_outer
    assert reader.validate_results.__code__ is reader.parent.validate_results.__code__
    assert reader.validate_results.__globals__['model'].validate_plan is reader.closed_validate
    calls=[]
    def native(*args):calls.append(args);return 'same-result'
    monkeypatch.setattr(model,'native_execution',lambda scope:SimpleNamespace(timed=native,repetition=1))
    for rank in range(6):
        execution=model.make_execution(dict(rank=rank));assert (execution.timed is native)==(rank!=2)
        assert execution.timed('forward',2,0,1024,'same-operation',13)=='same-result'
    assert calls==[('forward',2,0,1024,'same-operation',13)]*6


def test_only_eight_selected_packets_enable_CPU_and_errors_restore_collection(monkeypatch):
    import torch
    calls=[];profiler=SimpleNamespace(toggle_collection_dynamic=lambda enabled,activities:calls.append(enabled))
    monkeypatch.setattr(model,'PROFILER',profiler);monkeypatch.setattr(model,'WINDOWS',0);monkeypatch.setattr(model,'CPU_ENABLED',False)
    monkeypatch.setattr(torch.profiler,'record_function',lambda label:nullcontext())
    def native(*args):assert model.CPU_ENABLED;return args
    execution=SimpleNamespace(repetition=1)
    for start in reversed(model.POLICY['CPU_backward_starts']):
        assert model.timed(native,execution,'backward',2,start,start+1024,'operation')==('backward',2,start,start+1024,'operation')
    assert model.WINDOWS==8 and not model.CPU_ENABLED and calls==[True,False]*8
    for repetition,phase,document,start in [(0,'backward',2,24576),(1,'forward',2,24576),(1,'backward',1,24576),(1,'backward',2,0)]:
        assert not model.selected(repetition,phase,document,start)
    def failed(*args):raise RuntimeError('native failure')
    with pytest.raises(RuntimeError,match='native failure'):model.timed(failed,execution,'backward',2,24576,25600,'operation')
    assert not model.CPU_ENABLED and calls[-2:]==[True,False]


def test_annotation_hooks_restore_inherited_methods_even_on_failure():
    cache=model.parent.pilot.Cache;before=dict(vars(cache));host=model.roots.Roots.read_host;encoded=model.roots.Roots.read_encoded;codec=model.codec.encode
    with pytest.raises(RuntimeError,match='failed peer'):
        with model.annotations():
            assert model.roots.Roots.read_host is not host and model.codec.encode is not codec
            raise RuntimeError('failed peer')
    assert dict(vars(cache))==before and model.roots.Roots.read_host is host and model.roots.Roots.read_encoded is encoded and model.codec.encode is codec and not model.RESTORES


def test_admission_rejects_arithmetic_cache_or_bound_changes(monkeypatch):
    previous=dict(operation={'targets':2027},updates=2,cost={'host':164},GPU_MLP={'2':[4,6,7,8]})
    refs={'previous':previous,'control':dict(passed=True,all_original_per_update_finite_Adam_SHA_change_replica_and_gradient_file_checks_retained=True)}
    monkeypatch.setattr(model.parent.pilot.parent.parent.parent,'reference',lambda ref:refs[ref])
    monkeypatch.setattr(model.parent,'validate_plan',lambda plan:dict(_checkpoint_identity_verified=True))
    plan={**previous,'kernel_profile_control_plan':'previous','kernel_profile_control_readout':'control','kernel_profile_policy':model.POLICY}
    assert model.validate_plan(plan)['_checkpoint_identity_verified']
    for key,value in [('operation',{'targets':2028}),('updates',3),('cost',{'host':165}),('GPU_MLP',{'2':[0,4,6,7,8]}),('kernel_profile_policy',{})]:
        with pytest.raises(AssertionError):model.validate_plan({**plan,key:value})
