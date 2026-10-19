import inspect
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from benchmarks.training_perf import large_sft_fresh_GPU4_VJP_model as model
from benchmarks.training_perf import large_sft_fresh_GPU4_VJP_readout as reader


def test_only_qualified_GPU4_shapes_layouts_stems_and_rows_dispatch(monkeypatch):
    marker=object();native=object();bf16=object();calls=[]
    class Tensor:
        ndim=2;dtype=bf16
        def __init__(self,shape,strides=None):self.shape=shape;self.strides=strides or (shape[1],1)
        def stride(self):return self.strides
        def matmul(self,weight):calls.append('native');return native
    incoming=Tensor((1024,21504));weight=Tensor((21504,5376));spec=dict(stem='model.language_model.layers.41.mlp.up_proj',shape=[21504,5376])
    def mm(torch,incoming,weight,unused,*,tile):assert unused is None and tile==(64,128,32);calls.append('fast');return marker
    monkeypatch.setattr(model.mm,'matmul',mm)
    cache=object.__new__(model.Cache);cache.stats=dict(rank=4,fast_calls=0,native_calls=0)
    assert cache.matmul(SimpleNamespace(bfloat16=bf16),incoming,weight,spec) is marker
    cache.stats['rank']=2
    assert cache.matmul(SimpleNamespace(bfloat16=bf16),incoming,weight,spec) is native
    cache.stats['rank']=4
    for actual in (Tensor((512,21504)),Tensor((1024,21504),(43008,1))):
        assert cache.matmul(SimpleNamespace(bfloat16=bf16),actual,weight,spec) is native
    assert cache.stats['fast_calls']==1 and cache.stats['native_calls']==3 and calls==['fast','native','native','native']


def test_original_training_and_owner_lifetimes_survive_invertible_profile_seams():
    assert model.source().replace(model.AFTER,model.BEFORE,1)==model.parent.parent.source()
    original=model.parent.parent.native_binding.__wrapped__;actual=model.native_binding.__wrapped__
    assert actual.__code__ is original.__code__ and actual.__globals__['Cache'] is model.Cache
    assert model.worker.__globals__['_make_execution'] is model.parent.make_execution
    assert model.worker.__globals__['schedule'].GPU_MLP==model.parent.GPU_MLP
    assert model.rank_source().replace("selective_fast_VJP=(int(os.environ['LOCAL_RANK'])==4)",'selective_fast_VJP=False',1)==inspect.getsource(model.parent.parent.rank_main)
    assert model.validator_source().replace("plan['selective_fast_VJP'] is True","plan['selective_fast_VJP'] is False",1)==model.parent.validator_source()


def test_timers_keep_original_digest_calls_validation_and_evidence(monkeypatch):
    calls=[];report={}
    def digest():calls.append('digest');return 'original_hash'
    scope=dict(report=report,repetition=1,digest=digest,before_update_digest='before')
    assert model.timed_digest(scope,'before')=='original_hash'
    def record(namespace):
        assert namespace['before_update_digest']=='before' and namespace['digest']()=='original_hash'
        namespace['report']['original_validation_ran']=True;return 'original_return'
    monkeypatch.setattr(model,'raw_record_optimizer',record)
    assert model.record_optimizer(scope)=='original_return'
    assert calls==['digest','digest'] and report['original_validation_ran']
    assert [(row['repetition'],row['phase']) for row in report['runtime_digest_profiles']]==[(1,'before'),(1,'after')]
    assert report['runtime_optimizer_validation_profiles'][0]['CPU_call_seconds']>=report['runtime_digest_profiles'][1]['CPU_call_seconds']


def test_native_bit_differences_are_diagnostics_but_structure_must_match(tmp_path):
    left=tmp_path/'left.safetensors';right=tmp_path/'right.safetensors'
    data=dict(gradient=torch.tensor([0.,1.],dtype=torch.bfloat16))
    save_file(data,str(left));save_file(data,str(right),metadata=dict(header='different'))
    assert reader.bitwise_diagnostic(left,right)['bitwise_equal']
    data['gradient'][0]=-0.;save_file(data,str(right))
    result=reader.bitwise_diagnostic(left,right)
    assert not result['bitwise_equal'] and result['different_tensors']==1 and result['diagnostic_only']
    save_file(dict(gradient=torch.zeros(3,dtype=torch.bfloat16)),str(right))
    with pytest.raises(AssertionError):reader.bitwise_diagnostic(left,right)


def test_deep_reader_keeps_all_other_checks_and_real_relay_archive_bindings():
    changed=reader.source()
    for before,after in reversed(reader.SEAMS):changed=changed.replace(after,before,1)
    assert changed==inspect.getsource(reader.parent.validate_results)
    actual=reader.validate_results.__globals__['model']
    assert actual.parent.wire.POLICY==reader.control.reader_model.parent.wire.POLICY
    assert actual.validate_plan.__globals__['_current_validate'].__globals__['_archived_sources'] is reader.control.archived_sources


def test_recipe_and_operation_require_unchanged_objective_and_actual_qualified_code(monkeypatch):
    previous=dict(token_GPU_MLP=list(model.GPU_MLP),operation={'loss':'original'},cost={'worker':720},selective_fast_VJP=False)
    candidate={**previous,'selective_fast_VJP':True};model.unchanged_recipe(candidate,previous)
    with pytest.raises(AssertionError):model.unchanged_recipe({**candidate,'operation':{}},previous)
    tile=dict(tile=list(model.TILE),all_full_and_tail_FP64_and_zero_passed=True,shortlisted=True)
    proof=dict(complete=True,passed=True,native_FP64_and_zero_all_passed=True,policy=model.operation.POLICY,
        model_loop_gain_proven=False,tiles=[tile],job={'job':True})
    job=dict(source_sha256={str(module.__file__):model.base.sha(module.__file__) for module in (model.mm,model.mm.parent)})
    monkeypatch.setattr(model.parent.parent,'reference',lambda reference:job if reference==proof['job'] else proof)
    assert model.qualified_operation({}) is proof
    tile['all_full_and_tail_FP64_and_zero_passed']=False
    with pytest.raises(AssertionError):model.qualified_operation({})
