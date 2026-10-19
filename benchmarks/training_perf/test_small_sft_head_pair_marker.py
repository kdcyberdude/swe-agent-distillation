"""Reusable markers preserve full async ownership and original cost timing."""
import inspect

from benchmarks.training_perf import small_sft_head_pair_marker as candidate
from benchmarks.training_perf import small_sft_head_pair_marker_probe as probe
from benchmarks.training_perf import test_small_sft_head_pair_batched as protocol
from benchmarks.training_perf import test_small_sft_head_pair as original


def test_single_marker_reuse_preserves_full_async_protocol(monkeypatch):
    events = []
    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing
            self.records = 0
            events.append(self)
        def record(self):
            self.records += 1
    monkeypatch.setattr(original.torch.cuda, 'Event', Event)
    monkeypatch.setattr(protocol, 'candidate', candidate)
    protocol.test_singleton_batch_preserves_full_async_protocol(monkeypatch)
    assert len(events) == 2
    assert [event.records for event in events] == [16, 16]


def test_cost_probe_only_substitutes_candidate_and_report_flag():
    source = inspect.getsource(probe.parent.main)
    changed = probe.rewrite(source)
    restored = changed.replace('from small_sft_head_pair_marker import HeadPair',
                               'from small_sft_head_pair import HeadPair', 1)
    restored = restored.replace('report=dict(marker_candidate=True,rank=rank,',
                                'report=dict(rank=rank,', 1)
    assert restored == source
    compile(changed, 'marker_cost_probe', 'exec')
