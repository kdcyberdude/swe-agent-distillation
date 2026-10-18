from types import SimpleNamespace
import pytest

from benchmarks.training_perf import large_sft_work_queue_control_probe as probe


def test_control_keeps_original_geometry_and_does_not_change_parent(monkeypatch):
    seen=[]
    monkeypatch.setattr(probe.parent,'validate_plan',lambda plan:seen.append(plan))
    for connections in (1,8,32):
        plan=dict(connections=connections,physical_gpus=[0,3,4])
        assert probe.validate_plan(plan) is plan
        assert plan['connections']==connections and seen[-1]=={**plan,'connections':8}
        current={'CUDA_DEVICE_MAX_CONNECTIONS':'4'}
        env=probe.configured_environment(plan,current)
        assert env['CUDA_DEVICE_MAX_CONNECTIONS']==env['CUDA_DEVICE_MAX_COPY_CONNECTIONS']==str(connections)
        assert current=={'CUDA_DEVICE_MAX_CONNECTIONS':'4'}
    with pytest.raises(AssertionError):probe.validate_plan(dict(connections=2))


def test_resource_query_uses_each_current_context_and_restores_device():
    class CUDA:
        card=2
        def current_device(self):return self.card
        def set_device(self,card):self.card=card
    cuda=CUDA();torch=SimpleNamespace(cuda=cuda)
    class Driver:
        CUresult=SimpleNamespace(CUDA_SUCCESS=0)
        CUdevResourceType=SimpleNamespace(CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG=1000)
        def cuCtxGetCurrent(self):return 0,cuda.card
        def cuCtxGetDevResource(self,context,kind):
            assert context==cuda.card and kind==1000
            if context==3:return 914,None
            return 0,SimpleNamespace(wqConfig=SimpleNamespace(device=context,wqConcurrencyLimit=1,sharingScope=0))
    rows=probe.context_resources(torch,[0,3,4],Driver())
    assert [row['physical_gpu'] for row in rows]==[0,3,4]
    assert rows[0]['concurrency_limit']==rows[2]['concurrency_limit']==1
    assert rows[1]==dict(physical_gpu=3,status=914) and cuda.card==2
