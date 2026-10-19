from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_fresh_GPU24_VJP_model as model
from benchmarks.training_perf import large_sft_fresh_GPU24_VJP_readout as reader


def test_only_the_two_qualified_physical_domains_use_the_same_fixed_tile(monkeypatch):
    bf16=object();fast=object();native=object();calls=[]
    class Tensor:
        ndim=2;dtype=bf16
        def __init__(self,shape,strides=None):self.shape=shape;self.strides=strides or (shape[1],1)
        def stride(self):return self.strides
        def matmul(self,weight):calls.append('native');return native
    def mm(torch,incoming,weight,unused,*,tile):assert tile==(64,128,32) and unused is None;calls.append('fast');return fast
    monkeypatch.setattr(model.parent.mm,'matmul',mm)
    cache=object.__new__(model.Cache);cache.stats=dict(rank=2,fast_calls=0,native_calls=0)
    torch=SimpleNamespace(bfloat16=bf16);incoming=Tensor((1024,21504));weight=Tensor((21504,5376))
    two=dict(stem='model.language_model.layers.0.mlp.gate_proj',shape=[21504,5376])
    four={**two,'stem':'model.language_model.layers.41.mlp.up_proj'}
    assert cache.matmul(torch,incoming,weight,two) is fast
    cache.stats['rank']=4;assert cache.matmul(torch,incoming,weight,four) is fast
    cache.stats['rank']=2;assert cache.matmul(torch,Tensor((334,21504)),weight,two) is fast
    for rank,spec,value in ((2,four,incoming),(4,two,incoming),(3,two,incoming),
        (2,two,Tensor((512,21504))),(2,two,Tensor((1024,21504),(43008,1)))):
        cache.stats['rank']=rank;assert cache.matmul(torch,value,weight,spec) is native
    assert len(model.STEMS[2])==19 and len(model.STEMS[4])==16
    assert cache.stats['fast_calls']==3 and cache.stats['native_calls']==5 and calls==['fast']*3+['native']*5


def test_all_original_update_checks_cache_placement_and_weight_lifetimes_remain():
    original=model.qualified_source()
    for before,after in reversed(model.QUALIFIED_SEAMS):original=original.replace(after,before,1)
    import inspect
    assert original==inspect.getsource(model.parent.qualified)
    assert model.Cache.matmul.__code__ is model.parent.Cache.matmul.__code__
    assert model.native_binding.__wrapped__.__code__ is model.original.__code__
    assert model.weights.__wrapped__.__code__ is model.original_weights.__code__
    assert model.worker.__code__ is model.parent.worker.__code__
    for name in ('_make_execution','_record_optimizer','_record_stage_profile','_timed_digest','schedule'):
        assert model.worker.__globals__[name] is model.parent.worker.__globals__[name]
    assert model.worker.__globals__['_resident'].binding is model.weights
    assert model.owned_rank.__globals__['anchors'] is model.parent.owned_rank.__globals__['anchors']
    assert model.rank_source().replace(model.RANK_AFTER,model.RANK_BEFORE,1)==model.parent.rank_source()
    assert model.GPU_MLP==model.parent.GPU_MLP and len(model.GPU_MLP)==31


def test_actual_gpu2_fp64_tail_cost_and_kernel_source_gates_are_mandatory(monkeypatch):
    tile=dict(tile=list(model.parent.TILE),shortlisted=True,all_full_and_tail_FP64_and_zero_passed=True)
    proof=dict(complete=True,passed=True,native_FP64_and_zero_all_passed=True,physical_gpu=2,policy=model.operation.POLICY,
        selected_tile_only=list(model.parent.TILE),tiles=[tile],model_loop_gain_proven=False,tail_timing_credit=0,job='job')
    job=dict(source_sha256={str(module.__file__):model.base.sha(module.__file__) for module in (model.parent.mm,model.parent.mm.parent)})
    monkeypatch.setattr(model.parent.parent.parent,'reference',lambda reference:job if reference=='job' else proof)
    assert model.qualified_operation('proof') is proof
    for key,value in (('physical_gpu',4),('native_FP64_and_zero_all_passed',False),('tail_timing_credit',1)):
        original=proof[key];proof[key]=value
        with pytest.raises(AssertionError):model.qualified_operation('proof')
        proof[key]=original
    tile['shortlisted']=False
    with pytest.raises(AssertionError):model.qualified_operation('proof')
    tile['shortlisted']=True;job['source_sha256'][str(model.parent.mm.__file__)]='changed'
    with pytest.raises(AssertionError):model.qualified_operation('proof')


def test_recipe_and_cost_must_match_closed_gpu4_control(monkeypatch):
    previous=dict(operation=dict(targets=2027),cost=dict(worker=720))
    proof=dict(passed=True,timing_instrumented=True,MFU_qualified=False)
    monkeypatch.setattr(model.parent.parent.parent,'reference',lambda r:previous if r=='plan' else proof)
    monkeypatch.setattr(model.parent,'validate_plan',lambda p:{**p,'_checkpoint_identity_verified':'unchanged'})
    monkeypatch.setattr(model,'qualified_operation',lambda r:proof)
    plan={**previous,'GPU4_VJP_control_plan':'plan','GPU4_VJP_control_readout':'control','GPU2_frozen_VJP_operation':'operation'}
    assert model.validate_plan(plan)['_checkpoint_identity_verified']=='unchanged'
    for field,value in (('cost',{}),('operation',{})):
        with pytest.raises(AssertionError):model.validate_plan({**plan,field:value})


def test_closed_reader_changes_only_dispatch_counts_and_keeps_archive_and_relay_checks():
    changed=reader.source()
    for before,after in reversed(reader.SEAMS):changed=changed.replace(after,before,1)
    assert changed==reader.parent.source()
    assert reader.closed_validate.__globals__['parent'].validate_plan is reader.parent.closed_validate
    assert reader.reader_model.parent.wire.POLICY==reader.parent.reader_model.parent.wire.POLICY
    assert reader.read_model.__globals__['validate_results'] is reader.validate_results
    assert reader.read_pilot.__globals__['read_model'] is reader.read_model
    assert '{2:10944,4:9216}.get(rank,0)' in reader.source()
