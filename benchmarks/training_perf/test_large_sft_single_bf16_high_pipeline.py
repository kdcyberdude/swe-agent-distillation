from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_single_bf16_high_pipeline as module


def test_actual_replace_requires_the_bound_CUDA_backend_not_only_a_plan_marker(monkeypatch):
    def joint(backend):
        def call():return backend
        return call
    def frame(name):
        operation=lambda:None
        operation.__globals__['_joint']=joint(SimpleNamespace(__name__=name))
        return SimpleNamespace(backward_operation=operation)
    execution=SimpleNamespace(layers=[SimpleNamespace(index=5,frame=frame('sft_single_BF16_high_PDS'))])
    monkeypatch.setattr(module,'_replace',lambda self:None)
    module.Stage.replace_global_frames(execution)
    assert execution.layers[0].frame.high_only_PDS_backend=='sft_single_BF16_high_PDS'
    execution.layers[0].frame=frame('original_dual_PDS')
    with pytest.raises(AssertionError,match='Actual high-only'):module.Stage.replace_global_frames(execution)


def test_worker_uses_real_high_frame_and_preserves_original_update_and_setup_bindings():
    assert module._replace.__globals__['attention'] is module.attention
    assert module._worker.__code__ is module.parent._worker.__code__
    assert module._worker.__globals__['layers'].Stage is module.Stage
    for key in ('schedule','_record_trajectory','_record_optimizer','_record_stage_profile','_record_allocator'):
        assert module._worker.__globals__[key] is module.parent._worker.__globals__[key]
    assert module.rank_main.__globals__['_worker'] is module._worker
    assert module.main.__globals__['validate_plan'] is module.validate_plan
