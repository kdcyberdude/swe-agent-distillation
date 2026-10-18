"""Fixed quotas, native oracle ownership, and bounded first-warmup reference scope."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import small_sft_zero_reconstruction_binding as candidate
from benchmarks.training_perf import small_sft_zero_reconstruction_run as worker


def test_wide_path_uses_original_native_oracle_and_narrow_stays_native(monkeypatch):
    native = lambda *args: 'native'
    module = SimpleNamespace(input_vjp=native, product=object(), gate=object())
    checks = []
    cache = SimpleNamespace(verifier=lambda *args: checks.append(args))

    def sparse(t, fast, x, incoming, weights):
        assert fast.input_vjp is native
        return 'candidate'
    monkeypatch.setattr(candidate.zero, 'input_vjp', sparse)
    candidate.configure_math(module, None, cache)
    narrow = SimpleNamespace(shape=(6144, 5))
    wide = SimpleNamespace(shape=(12288, 5))
    assert module.input_vjp(None, 'x', 'g', narrow, narrow, narrow) == 'native'
    assert module.input_vjp(None, 'x', 'g', wide, wide, wide) == 'candidate'
    assert len(checks) == 1 and checks[0][-1].input_vjp is native
    assert checks[0][0].gate_proj.weight is wide


@pytest.mark.parametrize('cap,quota,limit', [(8, 4, 35), (12, 10, 70)])
def test_fixed_quota_and_first_warmup_reference_limit(cap, quota, limit):
    private = candidate.build()
    torch = SimpleNamespace(cuda=SimpleNamespace(get_device_capability=lambda: (cap, 0),
                                                is_initialized=lambda: False))
    stores = []
    original = private.ForwardCache

    def factory(t, **kwargs):
        stores.append(original(t, **kwargs))
        return stores[-1]
    private.ForwardCache = factory

    def stop(path, name):
        raise RuntimeError('stop before model load')
    private.load = stop
    with pytest.raises(RuntimeError, match='stop before model load'):
        with private.binding(torch, None, enabled=True, resident=True):
            pass
    cache = stores[0]
    assert cache.budgets == {6144: quota * 2**30, 12288: 0}

    class MLP:
        gate_proj = SimpleNamespace(weight=SimpleNamespace(shape=(6144, 5)))
    mlp = MLP()
    inputs = SimpleNamespace(shape=(1, 2, 5))
    sentinel = object()
    cache.verifier = sentinel
    for _ in range(limit):
        cache.begin_forward(mlp, inputs, 2)
    assert cache.verifier is sentinel
    cache.begin_forward(mlp, inputs, 2)
    assert cache.verifier is None
    cache.release()


def test_runner_source_inverse():
    source = Path(candidate.__file__).with_name('small_sft_forward_cache_run.py').read_text()
    changed = worker.rewrite(source)
    compile(changed, 'zero_worker', 'exec')
    assert changed.replace("'../small_sft_zero_reconstruction_binding.py'", "'../small_sft_forward_cache.py'").replace(
        'narrow-only INT8 context plus wide zero-row gate/up replay; requested FP32 references cover every chunk of the first warmup',
        'bounded actual-forward INT8 context') == source
