from benchmarks.training_perf import large_sft_score_delta_pack as candidate


def test_native_delta_tree_inverse_and_separate_rounding_probability_derivative():
    source = candidate.source()
    assert source.count('gpu_reduce_kernel<float,float,4,4>(iter,ops,0.0f);') == 1
    assert source.count('setReduceConfig<float,float,4,4>(iter)') == 1
    assert source.count('const float p=std::exp(value-statistics[2*row])/statistics[2*row+1];') == 1
    assert source.count('const float p=std::exp(value-maximum)/sum;') == 1
    assert 'const float ds=__fmul_rn(p,__fsub_rn(incoming.val[j],reduced));' in source
    assert source.count('__float2bfloat16_rn') == 4
    assert source.count('query_start>0') == 2
    assert 'float* probability,float* derivative' in source
