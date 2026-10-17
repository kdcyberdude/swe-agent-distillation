from benchmarks.training_perf.inference_adk_readout import (
    BF16_FP32_ACCUM_TFLOPS, FP8_FP32_ACCUM_TFLOPS, precision_reference, weighted)


def test_counter_interval_clipping_does_not_fill_unobserved_gaps():
    # Four unit intervals at rate2, then an unobserved6-second gap.
    values = [(0,2),(1,2),(2,2),(3,2),(4,2),(10,9)]
    result = weighted(values,.5,9,max_gap=1.1)
    assert result['integral'] == 7
    assert result['mean'] == 2
    assert result['coverage_fraction'] == 3.5/8.5
    assert result['max_sample_gap_seconds'] == 6


def test_original_fp8_and_ignored_bf16_matrices_use_distinct_peak_rates():
    ledger=dict(fp8_projections_per_query=100,bf16_projections_per_query=10)
    work=dict(queries=2,components=dict(attention=20,output_head=30,gdn_matrix=0,gdn_convolution=0))
    value=precision_reference(ledger,work)
    expected=200/(sum(FP8_FP32_ACCUM_TFLOPS)*1e12)+70/(sum(BF16_FP32_ACCUM_TFLOPS)*1e12)
    assert value['lower_seconds']==value['upper_seconds']==expected
    assert value['FP8_projection_FLOPs']==200 and value['BF16_matrix_FLOPs']==70
