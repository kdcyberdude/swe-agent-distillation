from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_fresh_model as model


def test_source_only_changes_missing_trajectory_metadata_and_keeps_actual_updates():
    source=model.source()
    assert source.replace(model.AFTER,model.BEFORE,1)==model.parent.parent.source()
    for text in ('received=routing.route','original.mean_allreduce','optimizer.step();_record_optimizer',
        "assert math.isfinite(norm) and norm>0",'p.grad.mul_(min(1.,1./norm))'):
        assert text in source
    assert model.worker.__globals__['_make_execution'] is model.parent.make_execution


def test_native_vjp_dispatch_never_calls_optional_kernel():
    cache=SimpleNamespace(stats=dict(native_calls=0,fast_calls=0))
    class Incoming:
        def matmul(self,weight):return ('original',weight)
    assert model.NativeCache.matmul(cache,None,Incoming(),'W',None)==('original','W')
    assert cache.stats==dict(native_calls=1,fast_calls=0)
    assert model.native_binding.__wrapped__.__globals__['Cache'] is model.NativeCache


def test_trajectory_retains_old_failure_and_missing_control_without_stopping_training():
    scope=dict(norm=4.,reference=2.,repetition=0,report={},plan=dict(quality_qualification_user_decision='decision'))
    model.trajectory(scope);row=scope['report']['gradient_trajectory_diagnostics'][0]
    assert row['diagnostic_only'] and not row['original_gate_passed']
    scope.update(reference=None,repetition=2);model.trajectory(scope)
    assert scope['report']['gradient_trajectory_diagnostics'][1]['reference_norm'] is None
    with pytest.raises(AssertionError):model.trajectory({**scope,'norm':float('nan')})
