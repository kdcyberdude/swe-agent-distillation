from contextlib import nullcontext
from types import SimpleNamespace
import pytest
from benchmarks.training_perf import large_sft_fresh_GPU4_packet_profile as model
from benchmarks.training_perf import large_sft_fresh_GPU4_packet_profile_readout as reader


def test_worker_and_deep_exact_state_reader_keep_every_original_instruction():
    assert model.worker.__code__ is model.parent.worker.__code__
    assert model.worker.__globals__=={**model.parent.worker.__globals__,'_make_execution':model.make_execution,
        '_record_stage_profile':model.record_profile}
    assert model.owned_rank.__globals__['_worker'] is model.worker and model.bound_rank.__globals__['owned_rank'] is model.owned_rank
    assert model.outer.__globals__['bound_outer'] is model.bound_outer
    assert reader.read_reuse.__code__ is reader.parent.read_reuse.__code__
    assert reader.validate_results.__code__ is reader.parent.validate_results.__code__
    assert reader.validate_results.__globals__['model'].validate_plan is reader.closed_validate
    assert reader.read_reuse.__globals__['read_completion'] is reader.read_completion


def test_only_sixteen_selected_packets_join_and_collect_CPU_and_CUDA(monkeypatch):
    import torch
    events=[];profiler=SimpleNamespace(toggle_collection_dynamic=lambda enabled,activities:events.append(('toggle',enabled,activities)))
    monkeypatch.setattr(model,'PROFILER',profiler);monkeypatch.setattr(model,'CPU_ENABLED',False);monkeypatch.setattr(model,'WINDOWS',[])
    monkeypatch.setattr(torch.cuda,'synchronize',lambda device:events.append(('join',device)))
    monkeypatch.setattr(torch.profiler,'record_function',lambda label:nullcontext())
    def original(*args):assert model.CPU_ENABLED;events.append(('native',));return 'unchanged'
    execution=SimpleNamespace(repetition=1)
    for phase in model.POLICY['phases']:
        for start in model.POLICY['starts']:
            assert model.timed(original,execution,phase,2,start,start+1024,'operation')=='unchanged'
    assert len(model.WINDOWS)==16 and not model.CPU_ENABLED
    expected=[('join',4),('toggle',True,model.activities(torch)),('native',),('join',4),('toggle',False,model.activities(torch))]
    assert events==expected*16
    for repetition,phase,document,start in ((0,'backward',2,24576),(1,'reset',2,24576),(1,'backward',1,24576),(1,'forward',2,0)):
        assert not model.selected(repetition,phase,document,start)
    events.clear()
    def failed(*args):raise RuntimeError('native failure')
    with pytest.raises(RuntimeError,match='native failure'):model.timed(failed,execution,'backward',2,24576,25600,'operation')
    assert events==[('join',4),('toggle',True,model.activities(torch)),('toggle',False,model.activities(torch))]
    assert not model.CPU_ENABLED


def test_annotations_restore_inherited_v4_decode_and_host_fields_on_failure():
    before=dict(vars(model.parent.parent.NativeCache));host=model.roots.Roots.read_host;encoded=model.roots.Roots.read_encoded;codec=model.codec.encode
    with pytest.raises(RuntimeError,match='failed peer'):
        with model.annotations():
            assert model.roots.Roots.read_host is not host and model.codec.encode is not codec
            raise RuntimeError('failed peer')
    assert dict(vars(model.parent.parent.NativeCache))==before and model.roots.Roots.read_host is host and model.roots.Roots.read_encoded is encoded
    assert model.codec.encode is codec and not model.RESTORES


def test_profile_gate_rejects_arithmetic_or_bound_changes(monkeypatch):
    previous=dict(operation={'targets':2027},updates=2,cost={'host':164},token_GPU_MLP=[4,6,7,8])
    refs={'previous':previous,'control':dict(passed=True,all18_owned_gradient_words_exact=True,all880_endpoint_words_exact=True)}
    monkeypatch.setattr(model,'reference',lambda ref:refs[ref]);monkeypatch.setattr(model.parent,'validate_plan',lambda plan:dict(_checkpoint_identity_verified=True))
    plan={**previous,'GPU4_profile_control_plan':'previous','GPU4_profile_control_readout':'control','GPU4_partial_profile_policy':model.POLICY}
    assert model.validate_plan(plan)['_checkpoint_identity_verified']
    for key,value in [('operation',{'targets':2028}),('cost',{'host':165}),('token_GPU_MLP',[0,4,6,7,8]),('GPU4_partial_profile_policy',{})]:
        with pytest.raises(AssertionError):model.validate_plan({**plan,key:value})
