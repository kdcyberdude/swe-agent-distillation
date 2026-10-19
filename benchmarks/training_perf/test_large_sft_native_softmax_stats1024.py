from benchmarks.training_perf import large_sft_native_softmax_stats1024 as variant
from benchmarks.training_perf import large_sft_softmax_stats1024_probe as probe
from benchmarks.training_perf.test_large_sft_native_softmax_stats import ROOT


def test_only_launch_width_and_namespace_change():
    upstream = (ROOT/'SoftMax.cu').read_text()
    license_text = (ROOT/'pytorch-LICENSE').read_text()
    source = variant.render(upstream,license_text)
    source = source.replace('sft_softmax_stats1024','sft_softmax_stats')
    source = source.replace('cached<<<rows,1024,0,','cached<<<rows,256,0,',1)
    assert source == variant.parent.render(upstream,license_text)


def test_model_fill_policy_probe_compiles():
    compile(probe.source(),'<cached1024-screen>','exec')
