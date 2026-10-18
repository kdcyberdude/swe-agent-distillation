"""Density observations preserve calls/values and restore private hooks."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import small_sft_mlp_density_run as candidate


def test_all_rows_observed_without_changing_vjp_or_invocation_order():
    class Cache:
        def begin_forward(self, module, inputs, chunk):
            return inputs

        def vjp_parts(self, torch, fast, module, inputs, incoming, chunk):
            return incoming * 2

    original = Cache.begin_forward, Cache.vjp_parts
    observer = candidate.Density(torch)
    observer.install(SimpleNamespace(ForwardCache=Cache))
    modules = [torch.nn.Linear(4, 7, bias=False) for _ in range(2)]
    for module in modules:
        module.gate_proj = SimpleNamespace(weight=torch.empty(7, 4))
    cache = Cache()
    x = torch.zeros(1, 5, 4, dtype=torch.bfloat16)
    try:
        for module in modules:
            assert cache.begin_forward(module, x, 3) is x
        for layer in (1, 0):
            incoming = x.clone()
            if layer == 1:
                incoming[:, (1, 4), 0] = 1
            expected = incoming.clone() * 2
            actual = cache.vjp_parts(torch, None, modules[layer], x, incoming, 3)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert [r['layer'] for r in observer.rows] == [1, 0]
        assert [r['nonzero_rows'] for r in observer.rows] == [2, 0]
        assert all(r['finite'] and r['total_rows'] == 5 for r in observer.rows)
    finally:
        observer.restore()
    assert (Cache.begin_forward, Cache.vjp_parts) == original


def test_worker_source_inverse_and_drift_rejection():
    source = Path(candidate.__file__).with_name('small_sft_forward_cache_run.py').read_text()
    changed = candidate.rewrite(source)
    compile(changed, 'density_worker', 'exec')
    assert changed.replace('        module = _density.install(module)\n', '', 1) == source
    with pytest.raises(ValueError):
        candidate.rewrite(source.replace('    def configure(module):\n', ''))
