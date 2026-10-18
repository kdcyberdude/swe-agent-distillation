import pytest

from benchmarks.training_perf import large_sft_work_queue_probe as probe


def plan():
    return dict(connections=32,physical_gpus=[0,3,4],GPU_UUIDs=['uuid']*6,streams=24,
        passes=2,sleep_cycles=20_000_000,worker_seconds=120)


def test_driver_settings_are_pinned_before_fresh_interpreter_without_mutating_parent():
    original=dict(CUDA_DEVICE_MAX_CONNECTIONS='1',CUDA_DEVICE_MAX_COPY_CONNECTIONS='1',CUDA_VISIBLE_DEVICES='retained')
    configured=probe.configured_environment(plan(),original)
    assert configured['CUDA_DEVICE_MAX_CONNECTIONS']==configured['CUDA_DEVICE_MAX_COPY_CONNECTIONS']=='32'
    assert configured['LARGE_SFT_WORK_QUEUE_READY']=='32' and configured['CUDA_VISIBLE_DEVICES']=='retained'
    assert original['CUDA_DEVICE_MAX_CONNECTIONS']==original['CUDA_DEVICE_MAX_COPY_CONNECTIONS']=='1'


def test_canary_rejects_gpu6_unbounded_sleep_and_unpaired_queue_count():
    for key,value in (('physical_gpus',[0,3,6]),('sleep_cycles',2_000_000_000),('worker_seconds',600),('connections',1)):
        with pytest.raises(AssertionError):probe.validate_plan({**plan(),key:value})
