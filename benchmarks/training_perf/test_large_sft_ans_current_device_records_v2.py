from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_ans_current_device_records_v2 as records


def fake_torch(device=2):
    tensor=SimpleNamespace(data_ptr=lambda:256,numel=lambda:257)
    return SimpleNamespace(cuda=SimpleNamespace(current_device=lambda:device,device=lambda _:nullcontext(),
        current_stream=lambda _:SimpleNamespace(cuda_stream=7)),device=lambda kind,index:(kind,index),
        uint8=object(),empty=lambda *a,**kw:tensor)


def test_real_factory_installs_selected_allocator_and_closes_original_buffer_ledger():
    torch=fake_torch();installed=[];nvcomp=SimpleNamespace(set_device_allocator=installed.append)
    with records.current_binding(torch,nvcomp,[3,0]) as proof:
        allocator=installed[-1]
        assert isinstance(allocator,records.Allocator) and allocator.devices==[2]
        stream=SimpleNamespace(device=2,ptr=7)
        buffer=allocator(257,stream)
        assert buffer.stream_handle is stream and allocator.ledger.live==257
        del buffer
        assert allocator.ledger.live==0
    assert installed[-1] is None and proof['restored'] and proof['live_requested_bytes']==0
    assert proof['allocation_calls']==1 and proof['device_streams']==[(2,7)]


def test_original_callback_still_rejects_other_device_and_other_stream():
    allocator=records.Allocator(fake_torch(),[2],records.allocation.Ledger())
    with pytest.raises(AssertionError,match='unselected device'):allocator(257,SimpleNamespace(device=1,ptr=7))
    with pytest.raises(AssertionError,match='another stream'):allocator(257,SimpleNamespace(device=2,ptr=9))


def test_real_constructor_rejects_gpu6_or_multiple_devices_before_installation():
    with pytest.raises(AssertionError):records.Allocator(fake_torch(6),[6],None)
    with pytest.raises(AssertionError):records.Allocator(fake_torch(),[2,1],None)


def test_native_callback_factory_and_initialize_code_are_inherited_exactly():
    assert records.Allocator.__call__ is records.allocation.Allocator.__call__
    assert records.binding.__wrapped__.__code__ is records.allocation.binding.__wrapped__.__code__
    assert records.initialize.__code__ is records.parent.initialize.__code__
    assert records.Backend.encode is records.parent.Backend.encode and records.Backend.decode is records.parent.Backend.decode
