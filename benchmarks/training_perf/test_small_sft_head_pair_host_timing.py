"""Retain the full protocol while removing every added CUDA event operation."""
import inspect

from benchmarks.training_perf import small_sft_head_pair_host_timing as candidate
from benchmarks.training_perf import small_sft_head_pair_host_probe as probe
from benchmarks.training_perf import test_small_sft_head_pair_stage_timing as staged


def test_host_wrappers_preserve_full_async_protocol(monkeypatch):
    monkeypatch.setattr(staged, 'candidate', candidate)
    staged.test_stage_wrappers_preserve_full_async_protocol(monkeypatch)


def test_host_clock_needs_no_cuda_or_device_events(monkeypatch):
    ticks = iter((100, 60_000_100, 90_000_100, 91_000_100))
    monkeypatch.setattr(candidate.time, 'monotonic_ns', lambda: next(ticks))
    timer = candidate.Timer(object())
    value = object()
    for sample, expected in enumerate(([100, 60_000_100], [90_000_100, 91_000_100])):
        timer.start_sample(object(), 'head_pair', sample)
        assert timer.call('peer.receive.wait', lambda: value) is value
        result = timer.finish_sample()
        assert result == dict(case='head_pair', sample=sample,
                              stages=[dict(label='peer.receive.wait', host_ns=expected)])
        assert timer.anchor is None
    assert timer.call('outside_sample', lambda: value) is value
    assert 'cuda' not in inspect.getsource(candidate.Timer)


def test_host_probe_preserves_execution_and_explicit_fences(monkeypatch):
    monkeypatch.setattr(staged, 'probe', probe)
    staged.test_probe_preserves_execution_and_explicit_fences()
