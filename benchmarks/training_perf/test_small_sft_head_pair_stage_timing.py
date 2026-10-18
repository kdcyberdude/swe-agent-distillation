"""Stage observation preserves async ownership and reuses completed events."""
import ast
import inspect
from types import SimpleNamespace

from benchmarks.training_perf import small_sft_head_pair_stage_timing as candidate
from benchmarks.training_perf import small_sft_head_pair_stage_probe as probe
from benchmarks.training_perf import test_small_sft_head_pair_batched as protocol


def test_stage_wrappers_preserve_full_async_protocol(monkeypatch):
    calls = []
    def timer(torch):
        def call(label, function, *args):
            calls.append(label)
            return function(*args)
        return SimpleNamespace(call=call)
    monkeypatch.setattr(candidate, 'Timer', timer)
    monkeypatch.setattr(protocol, 'candidate', candidate)
    protocol.test_singleton_batch_preserves_full_async_protocol(monkeypatch)
    assert len(calls) == 3*(14+12)
    assert sum(label.endswith('.wait') for label in calls) == 30


def test_preallocated_events_are_reused_and_read_after_sample():
    clock = SimpleNamespace(ms=0.)
    allocated = []
    class Event:
        def __init__(self, **kwargs):
            allocated.append(self)
        def record(self):
            self.ms = clock.ms
        def elapsed_time(self, other):
            return other.ms-self.ms
    timer = candidate.Timer(SimpleNamespace(cuda=SimpleNamespace(Event=Event)))
    assert len(allocated) == 28
    anchor = Event()
    value = object()
    for sample, duration in enumerate((60., 1.)):
        anchor.record()
        timer.start_sample(anchor, 'head_pair', sample)
        def delayed():
            clock.ms += duration
            return value
        assert timer.call('peer.receive.wait', delayed) is value
        row = timer.finish_sample()
        assert row['case'] == 'head_pair' and row['sample'] == sample
        assert row['stages'][0]['device_ms'] == [0., duration]
        assert row['stages'][0]['host_ns'][0] <= row['stages'][0]['host_ns'][1]
        assert timer.anchor is None and len(allocated) == 29
    # Native gross comparisons run before the timed loop without markers.
    assert timer.call('outside_sample', lambda: value) is value


def test_probe_preserves_execution_and_explicit_fences():
    source = inspect.getsource(probe.parent.main)
    changed = probe.rewrite(source)
    def counts(text):
        return {name: sum(isinstance(n, ast.Call) and
            ((isinstance(n.func, ast.Name) and n.func.id == name) or
             (isinstance(n.func, ast.Attribute) and n.func.attr == name))
            for n in ast.walk(ast.parse(text)))
            for name in ('execute', 'synchronize', 'barrier', 'record')}
    assert counts(source) == counts(changed)
    assert 'torch.profiler' not in changed and 'range(7)' in changed
    assert changed.index('samples.append(') < changed.index('pair.timer.finish_sample()')
    assert 'stage_timing_diagnostic=True' in changed
    assert 'gc.callbacks.append(collect_gc)' in changed
    compile(changed, 'stage_diagnostic', 'exec')
