import pytest

from benchmarks.training_perf import large_sft_persistent_score_delta_run as candidate


def test_scope_keeps_native_warm_checks_and_restores_after_failure(monkeypatch):
    original = candidate.attention.compute
    source = candidate.source()
    assert 'Warm delta bytes differ' in source
    assert 'Warm joint P/dS pack bytes differ' in source
    assert "'_empty_fill':empty_fill" in source
    with pytest.raises(RuntimeError,match='retained failure'):
        with candidate.scoped_compute():
            assert candidate.attention.compute is not original
            assert candidate.attention.compute.__globals__['_persistent'] is candidate.kernel
            raise RuntimeError('retained failure')
    assert candidate.attention.compute is original


def test_scoped_builder_preserves_original_empty_fill_and_ownership(monkeypatch):
    sentinel = object()
    def original():pass
    monkeypatch.setattr(candidate.attention.backward,'compute',lambda *args:(original,{},sentinel))
    for module in (candidate.kernel,candidate.attention.fused.parent,candidate.attention.exporter.parent):
        monkeypatch.setattr(module,'bind',lambda *args:object())
    with candidate.scoped_compute():
        operation,_,empty_fill = candidate.attention.compute(object(),object())
        assert operation.__globals__['_empty_fill'] is empty_fill is sentinel
        assert operation.__globals__['state'] is candidate.attention.state
