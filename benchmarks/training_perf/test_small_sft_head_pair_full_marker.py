"""Event-only stage boundaries preserve all paired work and original timing."""
import inspect

from benchmarks.training_perf import small_sft_head_pair_full_marker as candidate
from benchmarks.training_perf import small_sft_head_pair_full_marker_probe as probe
from benchmarks.training_perf import test_small_sft_head_pair_batched as protocol
from benchmarks.training_perf import test_small_sft_head_pair as original


def test_event_ring_preserves_full_async_protocol_without_queries(monkeypatch):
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
    assert len(events) == 56
    assert all(event.records == 4 for event in events[:28])
    assert sorted(event.records for event in events[28:]) == [3]*12+[4]*16


def test_full_marker_cost_probe_has_exact_original_timing_body():
    source = inspect.getsource(probe.parent.main)
    changed = probe.rewrite(source)
    restored = changed.replace('from small_sft_head_pair_full_marker import HeadPair',
                               'from small_sft_head_pair import HeadPair', 1)
    restored = restored.replace('report=dict(full_marker_candidate=True,rank=rank,',
                                'report=dict(rank=rank,', 1)
    assert restored == source
    compile(changed, 'full_marker_cost_probe', 'exec')
