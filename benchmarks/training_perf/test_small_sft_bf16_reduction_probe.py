"""An opt-in precision screen must restore the original global reduction policy."""
from types import SimpleNamespace

import pytest

from benchmarks.training_perf.small_sft_bf16_reduction_probe import input_vjp


@pytest.mark.parametrize('failure', [False, True])
@pytest.mark.parametrize('previous', [False, True])
def test_reduction_policy_is_scoped_and_restored(previous, failure):
    flags = SimpleNamespace(allow_bf16_reduced_precision_reduction=previous)
    torch = SimpleNamespace(backends=SimpleNamespace(cuda=SimpleNamespace(matmul=flags)))
    calls = []

    def operation(torch, x, incoming, *weights):
        assert flags.allow_bf16_reduced_precision_reduction is True
        calls.append((x, incoming, weights))
        if failure:
            raise RuntimeError('operation failed')
        return 'gradient'

    fast = SimpleNamespace(input_vjp=operation)
    if failure:
        with pytest.raises(RuntimeError, match='operation failed'):
            input_vjp(torch, fast, 'x', 'dy', (1, 2, 3), ())
    else:
        assert input_vjp(torch, fast, 'x', 'dy', (1, 2, 3), ()) == 'gradient'
    assert calls == [('x', 'dy', (1, 2, 3))]
    assert flags.allow_bf16_reduced_precision_reduction is previous


@pytest.mark.parametrize('provider', ['small_sft_bf16_reduction_probe', 'small_sft_half_recompute_probe'])
def test_actual_probe_factory_compiles_before_gpu_admission(monkeypatch, provider):
    from importlib import import_module
    module = import_module('benchmarks.training_perf.' + provider)

    class Parser:
        def __init__(self, **kwargs):
            pass

        def add_argument(self, *args, **kwargs):
            pass

        def parse_args(self):
            raise RuntimeError('reached compiled probe')

    monkeypatch.setattr(module.parent.argparse, 'ArgumentParser', Parser)
    with pytest.raises(RuntimeError, match='reached compiled probe'):
        module.main()
