import inspect

import pytest
import torch

from benchmarks.training_perf import large_sft_native_norm_stats_run as candidate


def test_actual_native_factory_uses_scoped_vjp_and_preserves_freshness_guard():
    native=candidate.native
    marker=object()
    create=candidate.FunctionType(native.create.__code__,{**native.create.__globals__,'vjp':marker},'create')
    create.__kwdefaults__=dict(native.create.__kwdefaults__)
    function=create(torch,type('Owner',(),{'__name__':'qat_actor_eager_native_norm_forward_v2'})(),enabled=True)
    cls=inspect.getclosurevars(function).nonlocals['RetiredChunks']
    assert cls.backward.__globals__['vjp'] is marker
    assert 'clear_native_marlin_gpu_cache' in cls.backward.__code__.co_names


def test_binding_restored_after_failure():
    original=candidate.native.binding
    with pytest.raises(RuntimeError,match='retained failure'):
        with candidate.scoped({'norm_native_reductions':True}):
            assert candidate.native.binding is not original
            raise RuntimeError('retained failure')
    assert candidate.native.binding is original


def test_current_fused_triton_plan_cannot_silently_bypass_candidate():
    with pytest.raises(AssertionError,match='Torch-reduction provider'):
        with candidate.scoped({'norm_native_reductions':False}):
            pytest.fail('Incorrect provider admitted')
