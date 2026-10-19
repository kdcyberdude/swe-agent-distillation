from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_fresh_long_worker as candidate


def test_source_preserves_arithmetic_and_changes_only_seed_stop_and_observation():
    original=candidate.parent.source();changed=candidate.source()
    for before,after in reversed(candidate.SEAMS):changed=changed.replace(after,before,1)
    assert changed==original
    assert candidate.worker.__globals__['_record_optimizer'] is candidate.parent.worker.__globals__['_record_optimizer']
    assert candidate.worker.__globals__['_resident'] is candidate.parent.worker.__globals__['_resident']
    assert candidate.make_execution.__globals__['GPU_MLP']==candidate.native_execution.__globals__['GPU_MLP']
    assert candidate.rank_main.__globals__['local'] is candidate.parent.local
    assert candidate.MAX_UPDATES==20 and '_completed_update(locals())' in candidate.source()


def test_seed_reference_and_profile_never_invent_controls_or_export_tensor_artifacts():
    plan=dict(seed=7,first_gradient_reference=2.)
    assert [candidate.reference(plan,n) for n in range(21)]==[2.,2.]+[None]*19
    assert all(candidate.reference({**plan,'seed':11},n) is None for n in range(21))
    with pytest.raises(AssertionError):candidate.reference(plan,21)
    scope=dict(execution=SimpleNamespace(collect=lambda n:dict(repetition=n)),report={},repetition=20,vjp_stats=dict(fast_calls=0))
    candidate.record_profile(scope)
    assert scope['report']['stage_service_profiles']==[dict(repetition=20)]
    assert scope['report']['per_update_owned_gradient_tensor_exports'] is False
    assert 'owned_document_gradients' not in scope['report']


def test_checkpoint_first_seed7_matches_original_and_seed11_repeats(monkeypatch):
    import torch
    import safetensors
    class Reader:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def keys(self):return []
    monkeypatch.setattr(safetensors,'safe_open',lambda *a,**kw:Reader())
    original=candidate.parent.worker.__globals__['materialize']
    monkeypatch.setitem(original.__globals__,'verify',lambda *a:dict(checkpoint_scalar_guard_preserved=True))
    class Torch:
        def __getattr__(self,name):return getattr(torch,name)
        def device(self,*args):return torch.device('cpu')
    def policy():
        result=torch.nn.Module()
        for name in ('lora_A','lora_B'):result.add_module(name,torch.nn.Linear(8,8,bias=False,device='meta'))
        return result
    native=SimpleNamespace(BASE=Path('/unused'))
    old=SimpleNamespace(resum=SimpleNamespace(checkpoint_key=lambda name:None,materialize_nonpersistent_buffers=lambda *a:None))
    baseline=policy();seven=policy();eleven=policy();again=policy();proxy=Torch()
    original(proxy,baseline,native,old,'cpu',1)
    for item,seed in ((seven,7),(eleven,11),(again,11)):candidate.materialize(proxy,item,native,old,'cpu',1,seed=seed)
    assert torch.equal(baseline.lora_A.weight,seven.lora_A.weight)
    assert not torch.equal(seven.lora_A.weight,eleven.lora_A.weight)
    assert torch.equal(eleven.lora_A.weight,again.lora_A.weight)
    assert torch.equal(eleven.lora_B.weight,again.lora_B.weight) and not bool(eleven.lora_B.weight.count_nonzero())


def test_final_close_joins_cuda_retires_pages_then_closes_observer():
    calls=[];pages=SimpleNamespace(physical_bytes=4096)
    def close():calls.append('pages');pages.physical_bytes=0
    layer=SimpleNamespace(index=47,frame=SimpleNamespace(release_alias_views=lambda:calls.append('views')))
    execution=SimpleNamespace(repetition=20,events=[],states=[SimpleNamespace(layers=[layer])],
        torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda:calls.append('cuda'))),
        KV_pools={47:SimpleNamespace(close=close,pages=pages)},
        packet_completion=SimpleNamespace(finish=lambda:calls.append('observer') or dict(closed=True)))
    assert candidate.Overlap.close(execution)==dict(all_external_KV_resources_released=True,all_document_bindings_restored=True)
    assert calls==['views','cuda','pages','observer'] and execution.packet_completion_report==dict(closed=True)
    execution.repetition=21
    with pytest.raises(AssertionError):candidate.Overlap.close(execution)
