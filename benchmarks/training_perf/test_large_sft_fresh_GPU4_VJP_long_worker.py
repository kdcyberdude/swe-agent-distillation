from benchmarks.training_perf import large_sft_fresh_GPU4_VJP_long_worker as candidate


def test_sustained_uses_pilot_cache47_weights_local_binding_and_rank4_dispatch():
    pilot=candidate.pilot;foundation=candidate.foundation
    assert candidate.make_execution.__code__ is foundation.make_execution.__code__
    assert candidate.make_execution.__globals__['GPU_MLP']==pilot.GPU_MLP
    assert 47 in pilot.GPU_MLP and 46 not in pilot.GPU_MLP and len(pilot.GPU_MLP)==31
    assert candidate.make_execution.__globals__['training'].Overlap is foundation.Overlap
    assert candidate.worker.__globals__['_resident'].binding is pilot.weights
    assert candidate.worker.__globals__['schedule'] is pilot.schedule
    assert candidate.owned_rank.__globals__['anchors'] is pilot.parent.placement
    assert candidate.owned_rank.__globals__['_worker'] is candidate.worker
    assert candidate.rank_main.__code__ is pilot.bound_rank.__code__
    assert candidate.rank_main.__globals__['local'] is foundation.parent.local
    assert candidate.rank_main.__globals__['owned_rank'] is candidate.owned_rank
    assert 'selective_fast_VJP=(int(os.environ[\'LOCAL_RANK\'])==4)' in pilot.rank_source()


def test_seed_stop_observer_and_original_optimizer_checks_are_inherited_without_timers():
    foundation=candidate.foundation;globals_=candidate.worker.__globals__
    assert candidate.worker.__code__ is foundation.worker.__code__
    for name in ('_materialize','_reference','_record_trajectory','_completed_update','_record_stage_profile'):
        assert globals_[name] is foundation.worker.__globals__[name]
    assert globals_['_record_optimizer'] is candidate.pilot.raw_record_optimizer
    assert '_timed_digest' not in globals_
    assert 'before_update_digest=digest()' in foundation.source()
    assert 'for repetition in range(21):' in foundation.source()
    assert "report['packet_completion']=execution.packet_completion_report" in foundation.source()
    assert 'if repetition and _completed_update(locals()):break' in foundation.source()
    assert not hasattr(candidate,'main')
