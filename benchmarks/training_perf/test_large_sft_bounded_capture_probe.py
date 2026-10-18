import inspect

import pytest

from benchmarks.training_perf import large_sft_bounded_capture_probe as worker


def test_changed_capture_count_fails_before_checkpoint_or_CUDA(monkeypatch):
    monkeypatch.setattr(worker,'identity',lambda record:pytest.fail('count guard must run first'))
    plan=dict(physical_gpu=3,worker_seconds=90,rows=1024,tagged_calls=9,
        untagged_calls_before=3,untagged_calls_after=3)
    with pytest.raises(AssertionError):worker.validate_plan(plan)


def test_actual_probe_keeps_public_native_math_and_checks_cuda_correlation():
    source=inspect.getsource(worker.main)
    assert 'use_atomic_add=False,use_fp32_reduce=True,is_zp_float=False' in source
    assert 'with capture.CPU_window()' in source
    assert "parsed['CUDA_Marlin_kernels']==14" in source and "parsed['matched_CUDA_Marlin_kernels']==8" in source
    assert 'actual.view(torch.int16),reference.view(torch.int16)' in source
    assert 'actual_SFT_FLOPs_credited=0' in source
