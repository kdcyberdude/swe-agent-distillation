import pytest

from benchmarks.training_perf import large_sft_marlin_resident_cache_v3 as worker


def test_ancestor_source_pin_cannot_qualify_a_different_active_decoder(monkeypatch):
    actual=worker.decoder.__file__;ancestor=worker.parent.decoder.__file__
    proof=dict(native_CUDA_repack_and_BF16_word_semantics_passed=True,all_decode_cost_gates_passed=True,
        tested_decoder_source=dict(path=ancestor,sha256='sha'),job_source_sha256={actual:'sha',ancestor:'sha'})
    monkeypatch.setattr(worker.parent.vjp.base,'sha',lambda _: 'sha')
    monkeypatch.setattr(worker.parent.vjp.base,'read',lambda _:proof)
    with pytest.raises(AssertionError,match='different decoder'):worker.validate_operation(dict(path='operation',sha256='sha'))
    proof['tested_decoder_source']=dict(path=actual,sha256='sha')
    assert worker.validate_operation(dict(path='operation',sha256='sha')) is proof


def test_decoder_dispatch_changes_without_mutating_pinned_lifecycle():
    assert worker.Cache.__init__.__code__ is worker.parent.Cache.__init__.__code__
    assert worker.Cache.decode.__code__ is worker.parent.Cache.decode.__code__
    assert worker.Cache.__init__.__globals__['decoder'] is worker.Cache.decode.__globals__['decoder'] is worker.decoder
    assert worker.parent.Cache.__init__.__globals__['decoder'] is worker.parent.decoder
    assert worker.Cache.__call__ is worker.parent.Cache.__call__
    assert worker.core_binding.__wrapped__.__code__ is worker.parent.binding.__wrapped__.__code__
    assert worker.core_binding.__wrapped__.__globals__['decoder'] is worker.decoder


def test_actual_inherited_constructor_and_hot_path_use_the_new_decoder(monkeypatch):
    from benchmarks.training_perf.test_large_sft_marlin_resident_cache import RawOwner,Tensor,spec
    owner=RawOwner();calls=[]
    monkeypatch.setattr(worker.decoder,'tables',lambda torch,device:(Tensor((1024,),4,device),Tensor((64,),4,device)))
    monkeypatch.setattr(worker.decoder,'decode',lambda *args,**kwargs:calls.append(kwargs) or 'new_decoder')
    cache=worker.Cache(owner,[0],6912,3);owner.native._native_prepared=cache
    assert cache.decode(spec('k'))=='new_decoder'
    assert calls==[dict(n=64,k=64,group_n=192,offset=64)]
    assert not owner.raw_items and owner.raw_bytes==0 and cache.retired_raw_bytes==4608
