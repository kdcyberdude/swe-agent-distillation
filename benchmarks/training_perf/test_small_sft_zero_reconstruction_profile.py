from collections import deque
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from benchmarks.training_perf import small_sft_zero_reconstruction_profile as candidate


def test_scopes_preserve_values_invocation_identity_and_restore():
    names = []

    @contextmanager
    def record(name):
        names.append(name)
        yield

    class Cache:
        def produce(self, call, index, original, mlp, part):
            return original(mlp, part)

        def vjp_parts(self, t, fast, mlp, inputs, incoming, chunk):
            return incoming

    original = Cache.produce, Cache.vjp_parts
    original_build = lambda: SimpleNamespace(ForwardCache=Cache)
    module = SimpleNamespace(build=original_build)
    scopes = candidate.CallScopes(SimpleNamespace(profiler=SimpleNamespace(record_function=record)))
    scopes.configure(module)
    module.build()
    cache = Cache()
    mlp = object()
    call = (mlp, 0)
    cache.pending = {mlp: deque([(call, (1, 17, 5), 8)])}
    part = object()
    incoming = object()
    try:
        assert cache.produce(call, 0, lambda m, p: p, mlp, part) is part
        assert cache.vjp_parts(None, None, mlp, SimpleNamespace(shape=(1, 17, 5)), incoming, 8) is incoming
        assert names == ['MLP_forward/tokens=17/chunk=0', 'MLP_VJP/tokens=17']
    finally:
        scopes.restore()
    assert (Cache.produce, Cache.vjp_parts) == original
    assert module.build is original_build


def test_profile_runner_source_inverse():
    source = Path(candidate.__file__).with_name('small_sft_forward_cache_run.py').read_text()
    changed = candidate.rewrite(source)
    compile(changed, 'scoped_profile', 'exec')
    assert changed.replace('        module = _call_scopes.configure(module)\n', '', 1) == candidate.recipe.rewrite(source)
