"""Separate timed work from delayed event bookkeeping in passive GC windows."""
import ast
import inspect
from types import SimpleNamespace

from benchmarks.training_perf import small_sft_head_pair_gc_v2_probe as candidate
from benchmarks.training_perf import test_small_sft_head_pair_gc_probe as original


def test_preserves_original_math_fences_and_collection_policy(monkeypatch):
    monkeypatch.setattr(original, 'probe', candidate)
    original.test_passive_gc_windows_preserve_math_fences_and_native_collection()


def test_gc_window_includes_event_record_and_excludes_postmeasurement_bookkeeping():
    clock = SimpleNamespace(seconds=10., ns_calls=0)
    def monotonic_ns():
        clock.ns_calls += 1
        return round(clock.seconds*1e9)
    events = []
    class Event:
        def __init__(self, **kwargs):
            self.index = len(events)
            events.append(self)
        def record(self):
            clock.seconds += .006 if self.index == 0 else .002
        def synchronize(self):
            clock.seconds += .004
        def elapsed_time(self, other):
            clock.seconds += .060
            return 185.
    synchronizations = []
    def synchronize():
        synchronizations.append(True)
        if len(synchronizations) == 2:
            clock.seconds += .003
    def execute(implementation):
        clock.seconds += .170
        return object()
    text = candidate.rewrite(inspect.getsource(candidate.parent.main))
    tree = ast.parse(text)
    loop = next(node for node in ast.walk(tree) if isinstance(node, ast.For)
                and isinstance(node.target, ast.Name) and node.target.id == '_')
    body = ast.Module(body=loop.body, type_ignores=[])
    scope = dict(torch=SimpleNamespace(cuda=SimpleNamespace(Event=Event, synchronize=synchronize)),
                 dist=SimpleNamespace(barrier=lambda **kwargs: None), group=None,
                 time=SimpleNamespace(monotonic=lambda: clock.seconds, monotonic_ns=monotonic_ns),
                 execute=execute, implementation=object(), samples=[], sample_windows=[],
                 label='head_pair', _=0)
    exec(compile(body, 'one_passive_GC_sample', 'exec'), scope)
    assert abs(scope['samples'][0]['wall_seconds']-.185) < 1e-12
    assert scope['sample_windows'] == [dict(case='head_pair', sample=0,
                                          start_ns=10_000_000_000, end_ns=10_185_000_000)]
    assert abs(clock.seconds-10.245) < 1e-12 and clock.ns_calls == 0
