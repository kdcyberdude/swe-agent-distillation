from benchmarks.training_perf import large_sft_high_softmax_stats as candidate


def test_actual_fused_and_cached_templates_keep_math_and_remove_low_writes(monkeypatch):
    original=candidate.parent.parent.SUFFIX+candidate.parent.cached_source()
    changed=candidate.transform(original);restored=changed
    for before,after in reversed(candidate.SEAMS):restored=restored.replace(after,before)
    assert restored==original
    assert changed.count('    auto low=high;')==2
    assert 'Packed hi,lo;' not in changed and 'lo.val[j]' not in changed
    assert 'reinterpret_cast<Packed*>(low)[offset] = lo;' not in changed
    for expression in ('const float p = std::exp(value-maximum)/sum;',
            'hi.val[j] = __float2bfloat16_rn(p);','if (probability) probability[column] = p;'):
        assert changed.count(expression)==original.count(expression)==2
    assert 'fused<<<rows,1024,128,' in changed and 'cached<<<rows,256,0,' in changed
    calls=[];monkeypatch.setitem(candidate._scope,'bind',lambda *args:calls.append(args) or 'extension')
    assert candidate.bind(None,'upstream','license','/alex/gemma_swe_artifacts/old_build')=='extension'
    assert calls==[(None,'upstream','license','/alex/gemma_swe_artifacts/native_softmax_high_stats_build_v2')]
