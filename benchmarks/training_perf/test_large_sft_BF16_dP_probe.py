import ast

from benchmarks.training_perf import large_sft_BF16_dP_probe as candidate


def test_real_GEMM_output_is_narrowed_but_FP64_reference_keeps_native_dP():
    source=candidate.source();ast.parse(source)
    assert 'dp_BF16 = torch.bmm(go,v[0,head,:end].T.unsqueeze(0))' in source
    assert 'backend.fused(logits,widened_dp,statistics,start,length,True)' in source
    assert 'delta_reference = (probability_reference*dp.double()).sum(-1,keepdim=True)' in source
    assert 'derivative_reference = probability_reference*(dp.double()-delta_reference)' in source
    assert "('probability_high',proposed[0],probability_reference)" in source
    assert "('derivative_high',proposed[2],derivative_reference)" in source
    assert "m['relative_L2'] <= .005" in source
    assert "m['max_representation_excess_over_RMS'] <= .02" in source
    assert "m['significant_outlier_count'] == 0" in source
    assert 'causal_zero and zero_pass' in source and 'len(report[\'cases\']) == 34' in source


def test_screen_reuses_current_kernel_and_cannot_claim_performance():
    source=candidate.source()
    assert "backend = _current.bind(torch,plan['control_build_directory'])" in source
    assert 'candidate.bind(' not in source and 'timing.timed(' not in source
    assert 'pipeline_speedup' not in source and 'def control():' not in source
    assert "row!=(0,32212,'actual',False)" in source
    assert 'MFU_qualified=False' in source and 'training_quality_qualified=False' in source
