import inspect

import pytest

from benchmarks.training_perf import large_sft_critical_gpu4_capture_probe as worker


def test_only_physical_target_changes_in_existing_cuda_output_and_correlation_canary():
    original=worker.parent.source();changed=worker.source()
    for before,after in reversed(worker.TARGETS):changed=changed.replace(after,before)
    assert changed==original
    assert 'for _ in range(3):check()' in worker.source()
    assert "parsed['CUDA_Marlin_kernels']==14" in worker.source()
    assert "parsed['matched_CUDA_Marlin_kernels']==8" in worker.source()
    assert 'actual.view(torch.int16),reference.view(torch.int16)' in worker.source()
    assert 'torch.cuda.set_device(4)' in worker.source() and '.cuda(3)' not in worker.source()


def test_plan_guard_changes_only_target_and_keeps_same_checkpoint_and_resource_checks():
    assert worker.plan_source().replace("plan['physical_gpu']==4","plan['physical_gpu']==3")==inspect.getsource(worker.parent.validate_plan)
    assert worker.main.__globals__['bounded'] is worker.parent.scope['bounded']
    assert worker.main.__globals__['validate_plan'] is worker.validate_plan


@pytest.mark.parametrize('gpu',(0,1,2,3,5,6))
def test_unadmitted_card_rejects_before_checkpoint_or_source_access(gpu):
    with pytest.raises(AssertionError):worker.validate_plan(dict(physical_gpu=gpu))
