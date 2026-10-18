"""NVTX observation retains the full async protocol and device completion."""
import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import small_sft_head_pair_nvtx as candidate
from benchmarks.training_perf import small_sft_head_pair_nsys_probe as probe
from benchmarks.training_perf import small_sft_head_pair_nsys_run as runner
from benchmarks.training_perf import test_small_sft_head_pair as original
from benchmarks.training_perf import test_small_sft_head_pair_batched as protocol


def test_nvtx_observes_full_weighted_async_protocol(monkeypatch):
    stack, calls = [], []
    def push(label):
        stack.append(label)
        calls.append(label)
    nvtx = SimpleNamespace(range_push=push, range_pop=lambda: stack.pop())
    monkeypatch.setattr(original.torch.cuda, 'nvtx', nvtx)
    monkeypatch.setattr(protocol, 'candidate', candidate)
    protocol.test_singleton_batch_preserves_full_async_protocol(monkeypatch)
    assert not stack and len(calls) == 3*(14+12)
    assert sum(label.endswith('.wait') for label in calls) == 30
    assert 'Event' not in inspect.getsource(candidate.Timer)


def test_nvtx_scope_closes_on_error():
    calls = []
    timer = candidate.Timer(SimpleNamespace(cuda=SimpleNamespace(nvtx=SimpleNamespace(
        range_push=lambda label: calls.append(label), range_pop=lambda: calls.append('pop')))))
    def fail():
        raise ValueError('original error')
    with pytest.raises(ValueError, match='original error'):
        timer.call('peer.receive.wait', fail)
    assert calls == ['peer.receive.wait', 'pop']


def test_probe_only_adds_scopes_lazy_init_samples_and_outside_fence():
    source = inspect.getsource(probe.parent.main)
    changed = probe.rewrite(source)
    restored = changed.replace("        if rank==0:torch.cuda.nvtx.range_push('head_pair.measurements')\n", '', 1)
    restored = restored.replace('        dist.barrier(group=group);torch.cuda.synchronize()\n        if rank==0:torch.cuda.nvtx.range_pop()\n', '', 1)
    for before, after in reversed(probe.EDITS):
        assert restored.count(after) == 1
        restored = restored.replace(after, before, 1)
    assert restored == probe.wall.rewrite(source)
    tree = ast.parse(changed)
    loop = next(n for n in ast.walk(tree) if isinstance(n, ast.For)
                and isinstance(n.target, ast.Name) and n.target.id == '_')
    clock = SimpleNamespace(seconds=10., pending=False, fences=0, scopes=[])
    def synchronize():
        clock.fences += 1
        if clock.pending:
            clock.seconds += .180
            clock.pending = False
    def execute(implementation):
        clock.pending = True
        return object()
    def monotonic():
        assert not clock.pending
        return clock.seconds
    cuda = SimpleNamespace(synchronize=synchronize, nvtx=SimpleNamespace(
        range_push=lambda label: clock.scopes.append(label), range_pop=lambda: clock.scopes.pop()))
    scope = dict(torch=SimpleNamespace(cuda=cuda), dist=SimpleNamespace(barrier=lambda **kwargs: None),
                 group=None, time=SimpleNamespace(monotonic=monotonic), execute=execute,
                 implementation=object(), samples=[], label='head_pair', _=20)
    exec(compile(ast.Module(body=loop.body, type_ignores=[]), 'one_nsys_sample', 'exec'), scope)
    assert clock.fences == 2 and not clock.pending and not clock.scopes
    assert abs(scope['samples'][0]['wall_seconds']-.180) < 1e-12
    assert changed.count('torch.cuda.synchronize()') == 3
    assert 'torch.profiler' not in changed and 'enable_timing' not in changed


def test_nsight_command_captures_children_without_extra_event_tracing():
    args = runner.command(Path('/repo'), Path('/inputs'), Path('/extension'), Path('/out'))
    for option in ('--trace=cuda,nvtx', '--sample=none', '--cpuctxsw=none',
                   '--cuda-event-trace=false', '--cuda-memory-usage=false',
                   '--capture-range=nvtx', '--nvtx-capture=head_pair.measurements',
                   '--capture-range-end=stop', '--kill=none', '--wait=all',
                   '--env-var=NSYS_NVTX_PROFILER_REGISTER_ONLY=0', '--export=sqlite',
                   '--nproc-per-node=6'):
        assert option in args
    assert not any('trace-fork-before-exec' in a for a in args)
    assert not any('CUDA_VISIBLE_DEVICES' in a for a in args)
