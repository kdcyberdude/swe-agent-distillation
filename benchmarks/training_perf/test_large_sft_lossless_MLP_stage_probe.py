from benchmarks.training_perf import large_sft_lossless_MLP_stage_probe as candidate


def test_real_canonical_caller_injects_the_new_timed_stage_without_mutating_original():
    assert candidate._run.__code__ is candidate.canonical.run.__code__
    assert candidate._run.__globals__['stage'].TimedStage is candidate.TimedStage
    assert candidate.TimedStage.__bases__==(candidate.stage.Stage,)
    assert candidate.canonical.stage.TimedStage is not candidate.TimedStage
    assert candidate._run.__globals__['canonical'] is candidate.canonical.canonical


def test_actual_timed_constructor_dispatches_through_new_cache_stage(monkeypatch):
    calls=[]
    monkeypatch.setattr(candidate.stage.Stage,'__init__',lambda self,*args,**kwargs:calls.append((args,kwargs)))
    execution=candidate.TimedStage('torch','policy',(0,1,2),'native',32212,{False:'positions'})
    assert calls==[(('torch','policy',(0,1,2),'native',32212,{False:'positions'}),{})]
    assert execution.events==[] and execution.iteration==0
