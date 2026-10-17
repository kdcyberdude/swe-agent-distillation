from types import SimpleNamespace

from benchmarks.training_perf import large_sft_centered_global_attention as worker


def test_only_global_forward_changes(monkeypatch):
    calls = []
    derivative = object()
    core = SimpleNamespace(forward=lambda *args:calls.append('native') or 'native',
        vjp=derivative,candidate_arithmetic='original')
    candidate = SimpleNamespace(forward=lambda *args:calls.append('online') or 'online')
    monkeypatch.setattr(worker.native,'create',lambda *args,**kw:core)
    monkeypatch.setattr(worker.online,'create',lambda *args,**kw:candidate)
    result = worker.create(None,enabled=True)
    assert result.vjp is derivative
    assert result.forward(None,None,None,None) == 'online'
    assert result.forward(None,None,None,1024) == 'native'
    assert calls == ['online','native']
