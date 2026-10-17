"""Verify the new forward does not replace or alter the qualified VJP."""
from types import SimpleNamespace
import pytest
from benchmarks.training_perf import large_sft_dual_flash_attention as candidate


@pytest.mark.parametrize('window', [None, 1024])
def test_preserves_represented_operands_and_backward(monkeypatch, window):
    calls = []
    q, k, v, incoming, result = (object() for _ in range(5))
    def vjp(*args):
        calls.append(('backward', args))
        return ('dq', 'dk', 'dv')
    def compute(*args):
        calls.append(('forward', args))
        return result
    core = SimpleNamespace(vjp=vjp, flags=object(), validate=object(),
        ledger=dict(local_forward=0, global_forward=0, fused_forward_calls=0))
    online = SimpleNamespace(forward=compute, ledger={})
    monkeypatch.setattr(candidate.backward, 'create', lambda *args, **kwargs: core)
    monkeypatch.setattr(candidate.forward, 'create', lambda *args, **kwargs: online)
    actual = candidate.create(None, enabled=True)
    assert actual.forward(q, k, v, window) is result
    assert actual.vjp(q, k, v, incoming, window) == ('dq', 'dk', 'dv')
    assert calls == [('forward', (q, k, v, window)), ('backward', (q, k, v, incoming, window))]
    assert actual.vjp is vjp and actual.dual_forward_ledger is online.ledger
    assert actual.ledger['local_forward' if window is not None else 'global_forward'] == 1


def test_requires_explicit_admission():
    with pytest.raises(ValueError, match='admission'):
        candidate.create(None)
