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


def test_weight_binding_preserves_every_owner_and_storage_guard():
    assert model.weight_source().replace(model.WEIGHT_AFTER,model.WEIGHT_BEFORE,1)==model.inspect.getsource(model.original)


def test_numerical_weight_admission_preserves_failed_cost_status(monkeypatch):
    proof=dict(complete=True,passed=False,all_decode_cost_gates_passed=False,
        native_CUDA_repack_and_BF16_word_semantics_passed=True,
        tested_decoder_source=dict(path=model.resident.decoder.__file__,sha256=model.base.sha(model.resident.decoder.__file__)))
    monkeypatch.setattr(model,'reference',lambda record:proof)
    assert model.numerical_weight_operation(None) is proof and proof['passed'] is False
    proof['native_CUDA_repack_and_BF16_word_semantics_passed']=False
    with pytest.raises(AssertionError):model.numerical_weight_operation(None)


def test_trajectory_retains_old_failure_and_missing_control_without_stopping_training():
    scope=dict(norm=4.,reference=2.,repetition=0,report={},plan=dict(quality_qualification_user_decision='decision'))
    model.trajectory(scope);row=scope['report']['gradient_trajectory_diagnostics'][0]
    assert row['diagnostic_only'] and not row['original_gate_passed']
    scope.update(reference=None,repetition=2);model.trajectory(scope)
    assert scope['report']['gradient_trajectory_diagnostics'][1]['reference_norm'] is None
    with pytest.raises(AssertionError):model.trajectory({**scope,'norm':float('nan')})


def test_allocator_fields_are_checked_before_cuda_and_satisfy_the_actual_hook(monkeypatch):
    hook=model.parent._worker.__globals__['_record_allocator'];canary=hook.__globals__['canary']
    version=model.base.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch/version.py'
    namespace={};exec(compile(version.read_text(),str(version),'exec'),namespace)
    plan=dict(allocator_configuration=canary.CONFIG,expandable_allocator_torch_commit=namespace['git_version'])
    model.validate_allocator(plan)
    for key in plan:
        with pytest.raises(KeyError):model.validate_allocator({name:value for name,value in plan.items() if name!=key})
        with pytest.raises(AssertionError):model.validate_allocator({**plan,key:'wrong'})
    monkeypatch.setenv('PYTORCH_ALLOC_CONF',canary.CONFIG)
    monkeypatch.setattr(canary,'expandable_storage',lambda torch,value:value=='routing buffer')
    torch=SimpleNamespace(version=SimpleNamespace(git_version=namespace['git_version']),
        cuda=SimpleNamespace(nccl=SimpleNamespace(version=lambda:(2,29,7))))
    scope=dict(torch=torch,rank=0,plan=plan,send='routing buffer',report={})
    hook(scope)
    assert scope['report']['expandable_allocator']['routing_buffer_storage_is_expandable']
