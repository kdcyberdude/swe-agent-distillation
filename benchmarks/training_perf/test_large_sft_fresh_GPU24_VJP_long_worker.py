from benchmarks.training_perf import large_sft_fresh_GPU24_VJP_long_worker as candidate


def test_two_card_long_worker_keeps_actual_weights_flags_cache_and_source_arithmetic():
    pilot=candidate.pilot;foundation=candidate.foundation
    assert candidate.worker.__code__ is foundation.worker.__code__
    assert candidate.worker.__globals__['_resident'].binding is pilot.weights
    for name in ('_make_execution','schedule','_materialize','_reference','_record_trajectory','_completed_update','_record_stage_profile','_record_optimizer'):
        assert candidate.worker.__globals__[name] is foundation.worker.__globals__[name]
    assert candidate.worker.__globals__['_make_execution'].__globals__['GPU_MLP']==pilot.GPU_MLP
    assert candidate.owned_rank.__globals__['anchors'] is foundation.owned_rank.__globals__['anchors']
    assert candidate.owned_rank.__globals__['_worker'] is candidate.worker
    assert candidate.rank_main.__code__ is pilot.bound_rank.__code__
    assert candidate.rank_main.__globals__['owned_rank'] is candidate.owned_rank
    assert candidate.rank_main.__globals__['local'] is foundation.rank_main.__globals__['local']
    assert "selective_fast_VJP=(int(os.environ['LOCAL_RANK']) in (2,4))" in pilot.rank_source()


def test_original_checks_seed_stop_and_completion_remain_without_extra_short_timers():
    assert '_timed_digest' not in candidate.worker.__globals__
    assert candidate.worker.__globals__['_record_optimizer'] is candidate.pilot.parent.raw_record_optimizer
    source=candidate.foundation.foundation.source()
    assert 'before_update_digest=digest()' in source and 'for repetition in range(21):' in source
    assert 'if repetition and _completed_update(locals()):break' in source
    assert "report['packet_completion']=execution.packet_completion_report" in source
    assert candidate.worker.__globals__['_record_stage_profile'] is candidate.foundation.foundation.record_profile
    assert not hasattr(candidate,'main')
