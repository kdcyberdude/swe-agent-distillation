from benchmarks.training_perf.inference_adk_readout import weighted


def test_counter_interval_clipping_does_not_fill_unobserved_gaps():
    # Four unit intervals at rate2, then an unobserved6-second gap.
    values = [(0,2),(1,2),(2,2),(3,2),(4,2),(10,9)]
    result = weighted(values,.5,9,max_gap=1.1)
    assert result['integral'] == 7
    assert result['mean'] == 2
    assert result['coverage_fraction'] == 3.5/8.5
    assert result['max_sample_gap_seconds'] == 6
