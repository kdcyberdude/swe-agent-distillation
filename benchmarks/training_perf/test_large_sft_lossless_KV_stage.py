from benchmarks.training_perf import large_sft_lossless_KV_stage as candidate
from benchmarks.training_perf import large_sft_canonical_lossless_KV_stage_probe as probe


def test_actual_local_constructor_uses_compressed_storage_and_original_ring_math():
    assert candidate._initialize.__code__ is candidate.parent.lookahead._initialize.__code__
    assert candidate._initialize.__globals__['values'].Cache is candidate.compressed.Cache
    assert candidate.parent.lookahead._initialize.__globals__['values'].Cache is candidate.compressed.values.Cache
    assert candidate.LocalLayer.backward is candidate.parent.lookahead.Layer.backward
    assert candidate.LocalLayer.previous_root is candidate.parent.lookahead.Layer.previous_root
    assert candidate.Stage.reset is candidate.parent.Stage.reset


def test_actual_stage_constructor_selects_the_composed_local_class_and_preserves_original(monkeypatch):
    calls=[]
    def create(*args,**kwargs):
        calls.append((args[2],kwargs));return type('Layer',(),{'module':type('Module',(),{'parameters':lambda self:()})()})()
    monkeypatch.setattr(candidate._lookahead,'Layer',create)
    execution=candidate.Stage('torch','policy',[0,1,2],'native',32212,{False:'positions'},GPU_MLP=[1])
    assert calls==[(0,dict(GPU_MLP=False,verify_native_base=False)),(1,dict(GPU_MLP=True,verify_native_base=False)),
        (2,dict(GPU_MLP=False,verify_native_base=False))]
    assert len(execution.rows)==3 and candidate.parent.lookahead.Layer is not create


def test_real_canonical_probe_and_timed_reset_keep_fresh_control_and_debug_then_nondebug(monkeypatch):
    assert probe._run.__code__ is probe.canonical.run.__code__
    assert probe._run.__globals__['stage'].TimedStage is probe.TimedStage
    assert probe.TimedStage.__bases__==(candidate.Stage,)
    calls=[]
    def initialize(self,*args,**kwargs):
        calls.append(kwargs);self.layers=[type('Layer',(),{'index':i,'verify_native_base':True})() for i in (0,1,2)]
    monkeypatch.setattr(candidate.Stage,'__init__',initialize)
    monkeypatch.setattr(candidate.Stage,'reset',lambda self,*args:None)
    execution=probe.TimedStage('torch','policy',[0,1,2],'native',32212,{False:'positions'})
    assert calls==[dict(GPU_MLP=(1,),verify_native_base=True)]
    execution.reset(32140,{False:'new positions'})
    assert execution.iteration==1 and all(layer.verify_native_base is False for layer in execution.layers)
