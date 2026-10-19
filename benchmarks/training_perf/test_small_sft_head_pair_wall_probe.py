"""Wall-only timing still waits for all asynchronous work on the device."""
import ast
import inspect
from types import SimpleNamespace

from benchmarks.training_perf import small_sft_head_pair_wall_probe as probe


def test_wall_probe_preserves_work_barriers_and_device_synchronizations():
    source = inspect.getsource(probe.parent.main)
    changed = probe.rewrite(source)
    def count(text, name):
        return sum(isinstance(n, ast.Call) and
                   ((isinstance(n.func, ast.Name) and n.func.id == name) or
                    (isinstance(n.func, ast.Attribute) and n.func.attr == name))
                   for n in ast.walk(ast.parse(text)))
    assert count(source, 'execute') == count(changed, 'execute')
    assert count(source, 'barrier') == count(changed, 'barrier')
    assert count(source, 'synchronize') == 3 and count(changed, 'synchronize') == 2
    assert changed.count('torch.cuda.synchronize()') == source.count('torch.cuda.synchronize()') == 2
    assert count(changed, 'Event') == count(changed, 'record') == count(changed, 'elapsed_time') == 0
    restored = changed
    for before, after in reversed(probe.EDITS):
        if after:
            restored = restored.replace(after, before, 1)
        else:
            anchor = '                started=time.monotonic();begin.record()'
            # Restore the removed declaration after restoring the start record.
            restored = restored.replace(anchor, before+anchor, 1)
    assert restored == source
    compile(changed, 'wall_only_probe', 'exec')


def test_wall_sample_includes_async_compute_and_transfer_completion():
    clock = SimpleNamespace(seconds=10., pending=False, synchronizations=0)
    def synchronize():
        clock.synchronizations += 1
        if clock.pending:
            clock.seconds += .180
            clock.pending = False
    def execute(implementation):
        clock.pending = True
        return object()
    def monotonic():
        assert not clock.pending
        return clock.seconds
    tree = ast.parse(probe.rewrite(inspect.getsource(probe.parent.main)))
    loop = next(n for n in ast.walk(tree) if isinstance(n, ast.For)
                and isinstance(n.target, ast.Name) and n.target.id == '_')
    body = ast.Module(body=loop.body, type_ignores=[])
    scope = dict(torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=synchronize)),
                 dist=SimpleNamespace(barrier=lambda **kwargs: None), group=None,
                 time=SimpleNamespace(monotonic=monotonic), execute=execute,
                 implementation=object(), samples=[])
    exec(compile(body, 'one_wall_sample', 'exec'), scope)
    assert clock.synchronizations == 2 and not clock.pending
    assert abs(scope['samples'][0]['wall_seconds']-.180) < 1e-12
    assert list(scope['samples'][0]) == ['wall_seconds']
