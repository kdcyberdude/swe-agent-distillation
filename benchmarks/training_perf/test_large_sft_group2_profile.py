from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_group2_profile as profile


def test_event_profile_keeps_returns_failures_and_separates_nested_spans():
    class Event:
        def __init__(self, **kwargs):
            assert kwargs == dict(enable_timing=True)
        def record(self):
            pass
        def elapsed_time(self, end):
            return 12.5
    weights = SimpleNamespace(cursor=SimpleNamespace(stage='recompute'))
    torch = SimpleNamespace(cuda=SimpleNamespace(Event=Event, synchronize=lambda: None))
    timer = profile.Timings(torch, weights)
    value = object()
    inner = timer.wrap(lambda: value, 'inner')
    outer = timer.wrap(inner, 'outer')
    assert outer() is value
    weights.cursor.stage = 'inner_backward'
    def fail():
        raise ValueError('original failure')
    with pytest.raises(ValueError, match='original failure'):
        timer.wrap(fail, 'failure')()
    rows = timer.read()
    assert [(r['label'], r['stage']) for r in rows] == [
        ('failure', 'inner_backward'), ('inner', 'recompute'), ('outer', 'recompute')]
    assert all(r['calls'] == 1 and r['stream_seconds'] == .0125 for r in rows)


def test_profile_worker_preserves_source_inverse(monkeypatch):
    monkeypatch.setenv('LOCAL_RANK', '2')
    function = profile.make_run(dict(norm_native_reductions=False,
        saved_decoders_per_group={str(i): 2 for i in range(6)}), SimpleNamespace(), object())
    assert function.sft600_source_inverse_verified
