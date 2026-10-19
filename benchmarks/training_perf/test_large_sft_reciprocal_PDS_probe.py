import ast

from benchmarks.training_perf import large_sft_reciprocal_PDS_probe as probe


def test_actual_input_cases_and_fixed_gates_include_both_consumed_high_planes():
    source=probe.source();ast.parse(source)
    assert "assert len(report['cases']) == 34" in source
    assert 'probability_reference = logits.double()' in source
    assert "m['relative_L2'] <= .005" in source and "m['max_representation_excess_over_RMS'] <= .02" in source
    assert "m['significant_outlier_count'] == 0" in source
    assert "('probability_high',proposed[0],probability_reference)" in source
    assert "('derivative_high',proposed[2],derivative_reference)" in source
    assert "passed = causal_zero and zero_pass and all(m['finite']" in source
    assert 'passed = all(bits)' not in source
    assert 'all_PH_DH_P_DS_bytes_equal=bits,all_delta_FP32_bytes_equal=delta_bits' in source
    assert 'zero_incoming_derivatives_exact=zero_pass' in source
    assert "row!=(0,32212,'actual',False)" in source


def test_current_backend_balanced_timing_and_early_cost_rejection_are_bound():
    source=probe.source()
    assert probe.run.__globals__['_current'] is probe.candidate.parent
    assert probe.run.__globals__['candidate'].bind is probe.candidate.bind
    assert 'return current.fused(logits,dp,statistics,start,length,False)' in source
    assert 'for rotation in range(3):' in source
    assert "if len(report['cases'])==1 and row['pipeline_speedup']<1.10:" in source
    assert 'publish();signal.alarm(0);return' in source
    assert 'assert card in (3,0)' in source
