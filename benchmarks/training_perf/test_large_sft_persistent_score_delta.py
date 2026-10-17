import ast
from benchmarks.training_perf import large_sft_persistent_score_delta as kernel
from benchmarks.training_perf import large_sft_persistent_score_delta_probe as probe


def test_vector4_mapping_covers_every_actual_large_global_plane_once():
    # Native aligned-vector reduction visits these exact indices on each lane.
    for classes in (*range(12288,32001,256),32078,32101,32140,32142,32157,32212):
        if classes%4:continue
        visits = [tid*4+tile*2048+j for tid in range(512) for tile in range(16)
            if tid*4+tile*2048<classes for j in range(4)]
        assert sorted(visits) == list(range(classes))
    assert 'config.step_input==512 && config.step_output==1' in kernel.SOURCE
    assert 'config.input_mult[0]==1 && config.input_mult[1]==32 && config.input_mult[2]==0' in kernel.SOURCE
    assert 'config.ctas_per_output==1' in kernel.SOURCE


def test_screen_preserves_all_fixed_numeric_gates_and_uses_current_timing_control():
    source = probe.source()
    ast.parse(source)
    assert 'assert len(report[\'cases\']) == 34' in source
    assert "m['relative_L2'] <= .005" in source
    assert "m['max_representation_excess_over_RMS'] <= .02" in source
    assert "m['significant_outlier_count'] == 0" in source
    assert "current.delta(logits,dp,statistics,start,length)" in source
    assert 'proposed_delta,*proposed = backend.fused' in source
    assert kernel.SOURCE.count('__float2bfloat16_rn') == 4
    assert '__fmul_rn(p,__fsub_rn(gradients.val[j],reduced))' in kernel.SOURCE
    assert 'attributes.numRegs<=128' in kernel.SOURCE
    assert 'float probabilities[64];' in kernel.SOURCE
    assert 'ld.global.v4.f32' in kernel.SOURCE
