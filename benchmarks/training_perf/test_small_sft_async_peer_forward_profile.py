"""NVTX attribution retains cache math, private binding and cleanup."""
from contextlib import contextmanager
import importlib.util
from pathlib import Path
from types import SimpleNamespace

from benchmarks.training_perf import small_sft_async_peer_forward as candidate
from benchmarks.training_perf import test_small_sft_async_peer_forward as original

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE/(name+'.py'))
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_nvtx_cache_scopes_preserve_exact_vjp_and_restore_private_build(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    profile = load('small_sft_async_peer_forward_profile')
    calls, active = [], []
    @contextmanager
    def scope(label):
        calls.append(label);active.append(label)
        try:
            yield
        finally:
            active.pop()
    scopes = profile.CallScopes(SimpleNamespace(profiler=SimpleNamespace(record_function=scope)))
    native = candidate.build
    try:
        profile.configure(candidate, scopes)
        assert candidate.scope['build'] is candidate.build and candidate.build is not native
        original.test_encoded_cache_records_owner_lifetime_and_keeps_exact_once_vjp(monkeypatch)
    finally:
        profile.restore(scopes)
    assert candidate.build is candidate.scope['build'] is native
    assert not scopes.hooks and not scopes.builds and not active
    assert calls == [f'MLP_forward/tokens=13/chunk={i}' for i in range(4)]+['MLP_VJP/tokens=13']


def test_profile_source_changes_only_cache_configuration(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    profile = load('small_sft_async_peer_forward_profile')
    source = (HERE/'small_sft_forward_cache_run.py').read_text()
    changed = profile.rewrite(source)
    assert changed.replace('        module = _configure_scope(module)\n', '', 1) == profile.parent.rewrite(source)
    compile(changed, 'NVTX_profile_recipe', 'exec')
    runner = load('small_sft_async_peer_forward_nsys')
    args = runner.command(Path('/repo'), Path('/extension'), Path('/out'))
    for value in ('--trace=cuda,nvtx', '--sample=none', '--cpuctxsw=none',
                  '--cuda-event-trace=false', '--cuda-memory-usage=false',
                  '--capture-range=none', '--wait=all', '--export=sqlite', '--nproc-per-node=6'):
        assert value in args
    assert '--profile' not in args and not any('trace-fork-before-exec' in a for a in args)
