import pytest

from inference_adk_qat_profile_readout import analyze, union_us


def test_union_does_not_double_count_overlap_or_nested_kernels():
    assert union_us([(10, 30), (15, 20), (25, 35), (40, 45)]) == 30
    with pytest.raises(ValueError, match='Negative'):
        union_us([(3, 2)])


def test_only_actual_GPU_kernels_count_and_identity_comes_from_kernel_metadata():
    data = dict(deviceProperties=[dict(id=2, name='RTX4090')], traceEvents=[
        dict(cat='cpu_op', ph='X', name='huge_CPU_annotation', ts=0, dur=100000),
        dict(cat='gpu_memcpy', ph='X', name='copy', ts=0, dur=10000),
        dict(cat='kernel', ph='X', name='void marlin::Marlin<test>', ts=100, dur=20,
             args={'device': 2, 'External id': 8}),
        dict(cat='kernel', ph='X', name='kernel_unified_attention', ts=110, dur=20,
             args={'device': 2}),
        dict(cat='cpu_op', ph='X', name='_C::marlin_gemm', ts=80, dur=100,
             args={'External id': 8, 'Input Dims': [[128, 1536], [], [], [], [48, 24576]]})])
    result = analyze(data)
    assert result['device'] == 2 and result['kernel_count'] == 2
    assert result['summed_kernel_ms'] == .04 and result['kernel_union_ms'] == .03
    assert result['kernel_groups_percent'] == dict(marlin=50, attention=50)
    assert result['linked_marlin_shapes'] == [dict(M=128, N=24576, K=1536, calls=1, kernel_ms=.02)]


def test_a_worker_trace_with_multiple_GPU_identities_is_rejected():
    data = dict(traceEvents=[dict(cat='kernel', ph='X', name='kernel', ts=0, dur=1,
        args={'device': device}) for device in (0, 1)])
    with pytest.raises(ValueError, match='one observed GPU'):
        analyze(data)
