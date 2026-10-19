"""Composition must preserve the native global path and both backward paths."""
from types import SimpleNamespace
import pytest
from benchmarks.training_perf import large_sft_local_dual_native_attention as candidate


@pytest.mark.parametrize('window,expected', [(None, 'native'), (1024, 'local')])
def test_forward_selection_preserves_operands_and_vjp(monkeypatch, window, expected):
    calls = []
    q, k, v, incoming = (object() for _ in range(4))
    def native_forward(*args):
        calls.append(('native', args)); return 'native-Y'
    def local_forward(*args):
        calls.append(('local', args)); return 'local-Y'
    def vjp(*args):
        calls.append(('backward', args)); return ('dq', 'dk', 'dv')
    core = SimpleNamespace(forward=native_forward, vjp=vjp, native_forward_ledger={})
    online = SimpleNamespace(forward=local_forward, ledger={})
    monkeypatch.setattr(candidate.native, 'create', lambda *args, **kwargs: core)
    monkeypatch.setattr(candidate.local, 'create', lambda *args, **kwargs: online)
    actual = candidate.create(None, enabled=True)
    assert actual.forward(q, k, v, window) == expected + '-Y'
    assert actual.vjp(q, k, v, incoming, window) == ('dq', 'dk', 'dv')
    assert calls == [(expected, (q, k, v, window)), ('backward', (q, k, v, incoming, window))]
    assert actual.vjp is vjp and actual.local_dual_forward_ledger is online.ledger


def test_requires_explicit_admission():
    with pytest.raises(ValueError, match='admission'):
        candidate.create(None)
