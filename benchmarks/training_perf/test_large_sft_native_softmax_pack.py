from pathlib import Path

from benchmarks.training_perf import large_sft_native_softmax_pack as fused


def test_installed_commit_native_reduction_and_mask_only_inverse():
    root = Path(__file__).resolve().parents[1]/'results/training_perf/large_sft_mfu40_20261015/research_sources'
    source = (root/'SoftMax.cu').read_text()
    rendered = fused.render(source,(root/'pytorch-LICENSE').read_text())
    # The native block tree and scalar exp/divide remain; no exp2 approximation.
    block = fused.section(source,'template <template<typename> class Reduction, typename T>\n__device__ __forceinline__\nT blockReduceWarp(',
        'template <template<typename> class Reduction, typename T>\n__device__ __forceinline__\nT blockReduceWarpInverse(')
    assert block in rendered
    assert 'std::exp(value-maximum)/sum' in rendered
    assert 'classes >= 12288' in rendered and 'classes%4 == 0' in rendered
    assert rendered.count('threadVal = r(threadVal, offset <= limit ? data[offset] : -CUDART_INF_F);') == 2
