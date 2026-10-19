from types import SimpleNamespace

from benchmarks.training_perf import large_sft_lossless31_KV_pipeline as candidate


def test_real_worker_validator_and_auditor_use31_layers_and_tighter_physical_headroom():
    assert candidate.rank_main.__code__ is candidate.parent.rank_main.__code__
    assert candidate.rank_main.__globals__['schedule'].GPU_MLP==candidate.GPU_MLP
    assert candidate.rank_main.__globals__['layers'].Stage is candidate.Stage
    assert candidate._geometry.validate_plan.__globals__['schedule'].GPU_MLP==candidate.GPU_MLP
    assert candidate._validate_storage_plan.__globals__['GPU_MLP']==candidate.GPU_MLP
    assert candidate._audit['validate_results'].__globals__['schedule'].GPU_MLP==candidate.GPU_MLP
    assert candidate.main.__globals__['rank_main'] is candidate.rank_main
    assert candidate.main.__globals__['validate_plan'] is candidate.validate_plan


def test_actual_stage_global_constructor_preserves_packed_provider_and_raw_host_cache():
    assert candidate._global_init.__code__ is candidate.packing.GlobalLayer.__init__.__code__
    assert candidate._global_init.__globals__['_global_provider'] is candidate.packing.provider
    assert candidate._global_init.__globals__['values'].Cache is candidate.rings.compressed.Cache
    assert candidate._stage_init.__globals__['parent'].GlobalLayer is candidate.GlobalLayer
    assert candidate._stage_init.__kwdefaults__['verify_native_base'] is False


def test_actual_reset_keeps_global_probability_parts_and_local_ring(monkeypatch):
    calls=[]
    monkeypatch.setattr(candidate._global,'provider',lambda layer,torch,total,device:
        (calls.append((layer.index,total,device)) or ('core','packed frame')))
    execution=object.__new__(candidate.Stage);execution.torch='torch'
    layer=SimpleNamespace(index=59,values=SimpleNamespace(closed=True,device='GPU',begin=lambda total:None),
        saved_fields={},fields=None)
    execution.layers=[layer];execution.reset(32101,{True:'positions'})
    assert calls==[(59,32101,'GPU')] and layer.frame=='packed frame'
    assert candidate._reset_frames.__globals__['_ring'] is candidate.rings.parent.lookahead.ring
