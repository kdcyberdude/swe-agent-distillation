from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_single_KV_frame as m
from benchmarks.training_perf import large_sft_single_KV_probe as probe


class Statistics:
    shape=(2048,2);dtype='FP32';requires_grad=False;device='mock';_version=0
    def stride(self):return (2,1)
    def storage_offset(self):return 0
    def data_ptr(self):return id(self)
    def numel(self):return 4096
    def element_size(self):return 4
    def is_contiguous(self):return True
    def view(self,dtype):return self


def state():
    torch=SimpleNamespace(float32='FP32',int32='INT32',equal=lambda a,b:a is b)
    cursor=SimpleNamespace(window=('forward',41))
    return m.State(torch,cursor,12288,(0,),32140),cursor


def test_single_head_statistics_preserve_bytes_identity_and_complete_visitation():
    row,cursor=state();statistics=Statistics()
    row.export(statistics,12032,256)
    assert set(row.values)=={(41,0,12032,256)} and row.bytes==16384
    cursor.window=('backward',41)
    with row.compute(12288,1):assert row.take(12032,256) is statistics
    row.finish()
    assert row.stored==row.consumed==1 and row.bytes==0 and row.context is None
    assert row.peer_fallbacks==0


def test_single_head_rejects_wrong_document_head_count_and_mutated_statistics():
    row,cursor=state();statistics=Statistics();row.export(statistics,12032,256)
    cursor.window=('backward',41)
    for total,heads in ((32140,1),(12288,2),(12288,4)):
        with pytest.raises(AssertionError):
            with row.compute(total,heads):pass
    statistics._version=1
    with pytest.raises(AssertionError,match='changed'):
        with row.compute(12288,1):row.take(12032,256)


def test_single_head_finish_rejects_missing_queries_and_duplicate_exports():
    row,cursor=state();row.export(Statistics(),12032,256)
    with pytest.raises(AssertionError):row.export(Statistics(),12032,256)
    with pytest.raises(AssertionError):row.finish()
    cursor.window=('backward',41)
    with pytest.raises(AssertionError,match='Incomplete'):
        with row.compute(12288,1):pass


def test_single_head_frame_rejects_full_head_shapes_before_any_tensor_operation():
    frame=m.Frame.__new__(m.Frame);frame.forward_cursor=m.traversal.Cursor(12288)
    q=SimpleNamespace(shape=(1,32,1024,512));kv=SimpleNamespace(shape=(1,4,1024,512))
    with pytest.raises(AssertionError):frame.forward(q,kv,kv,0)
    frame.backward_cursor=m.traversal.Cursor(12288,True)
    incoming=SimpleNamespace(shape=(1,1024,32,512))
    with pytest.raises(AssertionError):frame.backward(q,incoming,11264)


def test_provider_keeps_high_PDS_and_native_step_globals_without_patching_originals():
    assert m._scope['persistent'] is m.parent._scope['persistent']
    assert m._scope['_single_transform'] is m.parent._scope['_single_transform']
    assert m._scope['attention'].compile_step is m.traversal.compile_step
    assert m._scope['current'].ownership.State is m.State
    assert m._scope['attention'].Frame is m.Frame
    assert m.parent._scope['current'].ownership.State is m.ownership.State
    assert m.parent._scope['attention'].Frame is m.traversal.Frame
    assert 'self.context=stream.compute(total,1)' in m.provider_source()
    with pytest.raises(AssertionError):m.replace('changed',[('original','replacement')])


@pytest.mark.parametrize('change',[dict(physical_gpus=[4,6]),dict(GPU_GiB=16)])
def test_probe_rejects_unowned_GPU_or_raised_memory_budget(change):
    plan=dict(physical_gpus=[4,0],GPU_UUIDs=['uuid']*6,
        cases=[[32140,'normal'],[32212,'normal'],[16384,'zero'],[16384,'outlier']],
        worker_seconds=240,host_GiB=16,GPU_GiB=8,updates=0)
    assert probe.validate_plan(plan) is plan
    with pytest.raises(AssertionError):probe.validate_plan({**plan,**change})
