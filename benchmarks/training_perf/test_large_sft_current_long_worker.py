from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_current_long_worker as candidate


def test_long_worker_changes_only_loop_initializer_reference_and_completion_reporting():
    source=candidate.source()
    assert 'range(14)' in source and 'optimizer_steps=13' in source
    assert "seed=plan['seed']" in source and '_reference(plan,repetition)' in source
    assert candidate.worker.__globals__['_record_optimizer'] is candidate.parent._worker.__globals__['_record_optimizer']
    assert candidate.worker.__globals__['schedule'] is candidate.parent.schedule
    assert candidate.make_execution.__globals__['GPU_MLP']==candidate.parent.GPU_MLP
    assert candidate.rank_main.__globals__['anchors'] is candidate.parent.placement
    assert 'torch.isfinite(p.grad).all()' in source and 'min(1.,1./norm)' in source
    assert 'optimizer.step()' in source and 'mean_allreduce(torch,dist,policy,enabled=True)' in source


def test_unknown_or_different_seed_native_norms_are_unavailable_diagnostics():
    plan=dict(seed=7,reference_gradient_norms=[2.,3.,4.],quality_qualification_user_decision='fixed FP64 and matched quality')
    assert [candidate.reference(plan,i) for i in range(14)]==[2.,3.,4.]+[None]*11
    plan['seed']=11
    assert all(candidate.reference(plan,i) is None for i in range(14))
    scope=dict(norm=5.,reference=None,repetition=13,report={},plan=plan)
    candidate.record_trajectory(scope)
    row=scope['report']['gradient_trajectory_diagnostics'][0]
    assert row['reference_norm'] is row['relative_error'] is row['original_gate_passed'] is None
    assert row['diagnostic_only'] and not row['matched_native_reference_available']
    for norm in (float('nan'),0.,-1.):
        with pytest.raises(AssertionError):candidate.record_trajectory({**scope,'norm':norm})


def test_seed7_initializer_is_identical_and_seed11_is_independent_and_repeatable(monkeypatch):
    import torch
    import safetensors
    class Reader:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def keys(self):return []
    monkeypatch.setattr(safetensors,'safe_open',lambda *args,**kwargs:Reader())
    verified=[]
    def verify(*args):verified.append(True);return dict(checkpoint_scalar_guard_preserved=True)
    monkeypatch.setitem(candidate.parent._worker.__globals__['materialize'].__globals__,'verify',verify)
    class Torch:
        def __getattr__(self,name):return getattr(torch,name)
        def device(self,*args):return torch.device('cpu')
    proxy=Torch()
    def policy():
        result=torch.nn.Module()
        for name in ('lora_A','lora_B'):result.add_module(name,torch.nn.Linear(8,8,bias=False,device='meta'))
        return result
    native=SimpleNamespace(BASE=Path('/unused'))
    old=SimpleNamespace(resum=SimpleNamespace(checkpoint_key=lambda name:None,materialize_nonpersistent_buffers=lambda *args:None))
    original=policy();seven=policy();eleven=policy();again=policy()
    candidate.parent._worker.__globals__['materialize'](proxy,original,native,old,'cpu',1)
    for item,seed in ((seven,7),(eleven,11),(again,11)):candidate.materialize(proxy,item,native,old,'cpu',1,seed=seed)
    assert torch.equal(original.lora_A.weight,seven.lora_A.weight)
    assert torch.equal(original.lora_B.weight,seven.lora_B.weight)
    assert not torch.equal(seven.lora_A.weight,eleven.lora_A.weight)
    assert torch.equal(eleven.lora_A.weight,again.lora_A.weight)
    assert torch.equal(eleven.lora_B.weight,again.lora_B.weight) and not bool(eleven.lora_B.weight.count_nonzero())
    assert len(verified)==4


def test_profile_retains_timing_and_dispatch_without_writing_tensor_artifacts():
    scope=dict(execution=SimpleNamespace(collect=lambda repetition:dict(repetition=repetition)),report={},repetition=13,vjp_stats={'calls':123})
    candidate.record_profile(scope)
    assert scope['report']['stage_service_profiles']==[dict(repetition=13)]
    assert scope['report']['selective_VJP_dispatch_by_update']==[dict(repetition=13,calls=123)]
    assert scope['report']['per_update_owned_gradient_tensor_exports'] is False
    assert 'owned_document_gradients' not in scope['report']


def test_completion_closes_after_native_cuda_join_and_resource_retirement():
    calls=[];pages=SimpleNamespace(physical_bytes=4096)
    def close_site():calls.append('close_site');pages.physical_bytes=0
    def finish():calls.append('finish_observer');return dict(closed=True)
    layer=SimpleNamespace(index=47,frame=SimpleNamespace(release_alias_views=lambda:calls.append('release_views')))
    execution=SimpleNamespace(repetition=2,events=[],states=[SimpleNamespace(layers=[layer])],
        torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda:calls.append('cuda_join'))),
        KV_pools={47:SimpleNamespace(close=close_site,pages=pages)},packet_completion=SimpleNamespace(finish=finish))
    with pytest.raises(AssertionError):candidate.Overlap.close(execution)
    assert not calls
    execution.repetition=13
    assert candidate.Overlap.close(execution)==dict(all_external_KV_resources_released=True,all_document_bindings_restored=True)
    assert calls==['release_views','cuda_join','close_site','finish_observer']
    assert execution.packet_completion_report==dict(closed=True)
