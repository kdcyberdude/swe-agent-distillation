from benchmarks.training_perf import large_sft_reciprocal_PDS as candidate


def test_only_probability_division_changes_and_native_tree_exp_and_stores_remain(monkeypatch):
    source=candidate.source();restored=source
    for before,after in reversed(candidate.SEAMS):restored=restored.replace(after,before,1)
    assert restored==candidate.parent.source()
    assert source.count('__frcp_rn(sum)')==1 and source.count('std::exp(value-maximum)')==1
    assert '__expf(' not in source and '--use_fast_math' not in candidate.binding_source()
    assert 'float probabilities[64]' in source and 'dim3(32,16)' in source
    assert 'shared[tid]=reduced;' in source and 'reduced=shared[0];' in source
    assert 'auto pl=ph,dh=at::empty_like(ph),dl=dh;' in source
    calls=[];monkeypatch.setitem(candidate._scope,'bind',lambda torch,path:calls.append(path) or 'extension')
    assert candidate.bind(None,'/alex/gemma_swe_artifacts/old_build')=='extension'
    assert calls==['/alex/gemma_swe_artifacts/reciprocal_high_PDS_build_v1']
