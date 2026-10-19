import ast

from benchmarks.training_perf import large_sft_recompute_PDS as kernel
from benchmarks.training_perf import large_sft_recompute_PDS_probe as probe


def test_recomputation_preserves_native_tree_and_isolates_extension(monkeypatch):
    source=kernel.source()
    assert 'float probabilities[64]' not in source
    assert source.count('std::exp(value-maximum)/sum;')==2
    assert 'shared[tid]=reduced;' in source and 'reduced=shared[0];' in source
    assert 'auto pl=ph,dh=at::empty_like(ph),dl=dh;' in source
    assert 'query_length<=256' in source and 'dim3(32,16)' in source
    calls=[]
    monkeypatch.setitem(kernel._scope,'bind',lambda torch,path:calls.append(path) or 'extension')
    assert kernel.bind(None,'/alex/gemma_swe_artifacts/current_build')=='extension'
    assert calls==['/alex/gemma_swe_artifacts/recompute_high_PDS_build_v1']


def test_probe_keeps_fixed_references_and_uses_high_control():
    source=probe.source();ast.parse(source)
    assert "assert len(report['cases']) == 34" in source
    assert 'probability_reference = logits.double()' in source
    assert 'm[\'relative_L2\'] <= .005' in source
    assert 'm[\'max_representation_excess_over_RMS\'] <= .02' in source
    assert 'm[\'significant_outlier_count\'] == 0' in source
    assert 'return current.fused(logits,dp,statistics,start,length,False)' in source
    assert '((0,ph),(2,dh),(4,p),(5,ds))' in source
    assert probe.run.__globals__['_current'] is kernel.parent
