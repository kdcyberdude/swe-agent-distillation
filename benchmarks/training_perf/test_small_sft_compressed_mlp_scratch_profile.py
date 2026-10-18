"""Current-best cache semantics and exact diagnostic recipe/command."""
from contextlib import contextmanager
import importlib.util
from pathlib import Path
from types import SimpleNamespace

from benchmarks.training_perf import small_sft_compressed_mlp_scratch_cache as cache
from benchmarks.training_perf import test_small_sft_selective_schedule as original

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name,HERE/(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_current_cache_reordered_roles_keep_values_and_restore(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    profile = load('small_sft_compressed_mlp_scratch_profile')
    monkeypatch.setattr(original,'candidate',cache)
    names,active = [],[]

    @contextmanager
    def record(name):
        names.append(name)
        active.append(name)
        try:
            yield
        finally:
            active.pop()
    scopes = profile.CallScopes(SimpleNamespace(profiler=SimpleNamespace(record_function=record)))
    build = cache.build
    try:
        scopes.configure(cache)
        assert cache.binding.__wrapped__.__globals__['build'] is cache.build
        original.test_cache_matches_rematerialized_inputs_in_either_role_order(
            ('peer','own'),('own','peer'))
    finally:
        scopes.restore()
    assert cache.build is cache.binding.__wrapped__.__globals__['build'] is build
    assert not active and not scopes.hooks and not scopes.builds and not scopes.binding_builds
    cycle = ([f'MLP_forward/tokens=9/chunk={i}' for i in range(3)]
             +[f'MLP_forward/tokens=13/chunk={i}' for i in range(4)]
             +['MLP_VJP/tokens=13','MLP_VJP/tokens=9'])
    assert names == cycle*2


def test_exact_current_recipe_and_bounded_all_six_command(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    profile = load('small_sft_compressed_mlp_scratch_profile')
    source = (HERE/'small_sft_forward_cache_run.py').read_text()
    changed = profile.rewrite(source)
    assert changed.replace('        module = _call_scopes.configure(module)\n','',1) == profile.parent.rewrite(source)
    assert "'../small_sft_compressed_mlp_scratch_cache.py'" in changed
    assert 'small_sft_async_peer_forward' not in changed
    compile(changed,'current_NVTX','exec')
    runner = load('small_sft_compressed_mlp_scratch_nsys')
    args = runner.command(Path('/repo'),Path('/extension'),Path('/out'))
    expected = runner.parent.command(Path('/repo'),Path('/extension'),Path('/out'))
    assert [a.replace('small_sft_compressed_mlp_scratch_profile.py','small_sft_async_peer_forward_profile.py') for a in args] == expected
    assert '--repeats' in args and args[args.index('--repeats')+1] == '1'
    assert '--profile' not in args and '--nproc-per-node=6' in args
