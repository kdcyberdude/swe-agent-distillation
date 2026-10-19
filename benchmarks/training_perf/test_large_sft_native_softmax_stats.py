from pathlib import Path

import pytest

from benchmarks.training_perf import large_sft_native_softmax_stats as stats

ROOT = Path(__file__).parent.parent/'results/training_perf/large_sft_mfu40_20261015/research_sources'


def test_export_source_preserves_all_original_reduction_and_probability_code():
    upstream = (ROOT/'SoftMax.cu').read_text()
    license_text = (ROOT/'pytorch-LICENSE').read_text()
    source = stats.render_export(upstream,license_text).replace('sft_softmax_stats','sft_softmax_pack')
    for before,after in reversed(stats.SEAMS):
        assert source.count(after) == 1
        source = source.replace(after,before,1)
    assert source == stats.parent.render(upstream,license_text)


def test_changed_upstream_is_rejected():
    with pytest.raises(AssertionError):
        stats.render((ROOT/'SoftMax.cu').read_text()+'\n',(ROOT/'pytorch-LICENSE').read_text())


def test_cached_kernel_preserves_native_probability_and_BF16_rounding_code():
    source = stats.cached_source()
    native = stats.parent.SUFFIX
    start = '    using Input ='
    end = 'std::vector<at::Tensor> '
    assert stats.parent.section(source,start,end) == stats.parent.section(native,start,end)
    assert source.count('const float maximum = statistics[2*blockIdx.x];') == 1
    assert source.count('const float sum = statistics[2*blockIdx.x+1];') == 1
    assert 'blockReduceWarp' not in source and 'ilpReduce' not in source


def test_complete_source_has_separate_export_and_cached_entrypoints():
    source = stats.render((ROOT/'SoftMax.cu').read_text(),(ROOT/'pytorch-LICENSE').read_text())
    assert source.count('__global__ void fused(') == 1
    assert source.count('__global__ void cached(') == 1
    assert source.count('PYBIND11_MODULE') == 1
