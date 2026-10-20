from benchmarks.training_perf import large_sft_fresh_cache33_long_retained_quality_readout as reader


def test_full_endpoint_seed_step_restore_scorer_and_bootstrap_comparison_survive():
    assert reader.closed.__code__ is reader.parent.closed.__code__
    assert reader.closed.__globals__=={**reader.parent.closed.__globals__,'pilot_reader':reader.pilot_reader,'__file__':reader.__file__,'__doc__':reader.__doc__}
    assert reader.compare is reader.parent.compare and reader.quality is reader.parent.quality
    assert reader.native_reader is reader.parent.native_reader


def test_qualification_reader_reaches_the_actual33_cache_common600_closure():
    assert reader.closed.__globals__['pilot_reader'].closed is reader.pilot_reader.closed
    assert reader.pilot_reader.model.GPU_MLP==reader.pilot_reader.legacy.schedule.GPU_MLP
    assert len(reader.pilot_reader.model.GPU_MLP)==33
    assert reader.closed.__globals__['compare'] is reader.compare
