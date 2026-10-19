import pytest
from types import SimpleNamespace

from benchmarks.training_perf import large_sft_recomputed_KV_frame as m


def test_only_statistics_input_changes_in_current_native_step():
    assert m.source().replace('_statistics(p,start,length)','_statistics(start,length)',1)==m.native_source()
    assert 'for start, end, key_start in blocks(total, window, reverse=backward):' in m.source()
    assert 'if window is None:return mm(high,value)' in m.source()
    assert 'dk, dv = _state' in m.source()
    assert 'return dq, dk[:,:,_start:_end].to(k.dtype), dv[:,:,_start:_end].to(v.dtype)' in m.source()


def test_bytecode_identity_includes_nested_code_and_constants():
    a=compile('def f():\n def g():return 1\n return g()','first','exec').co_consts[0]
    b=compile('def f():\n def g():return 1\n return g()','second','exec').co_consts[0]
    c=compile('def f():\n def g():return 2\n return g()','third','exec').co_consts[0]
    assert m.code_identity(a)==m.code_identity(b)
    assert m.code_identity(a)!=m.code_identity(c)


def test_helper_rejects_forward_attention_and_duplicate_backward_before_GPU_access():
    frame=m.Frame.__new__(m.Frame)
    with pytest.raises(AssertionError,match='no forward attention'):frame.forward()
    frame.closed=False;frame.backward_cursor=object()
    with pytest.raises(AssertionError,match='One backward'):frame.begin_backward()


def test_constructor_keeps_native_device_and_rejects_wrong_stream_or_payload_dtype(monkeypatch):
    stream=[7];current=[5];device=SimpleNamespace(type='cuda',index=5)
    def full(shape,value,device,dtype):return SimpleNamespace(shape=shape,device=device,dtype=dtype)
    torch=SimpleNamespace(bfloat16='BF16',full=full,
        full_like=lambda value,fill:full(value.shape,fill,value.device,value.dtype),
        cuda=SimpleNamespace(current_stream=lambda device:SimpleNamespace(cuda_stream=stream[0]),current_device=lambda:current[0]))
    monkeypatch.setattr(m,'bind',lambda *args:SimpleNamespace(operation=object(),report={}))
    frame=m.Frame(torch,12288,device,index=41)
    assert frame.device is device and frame.k.shape==frame.v.shape==(1,1,12288,512)
    bad=SimpleNamespace(dtype='FP32',device=device)
    with pytest.raises(AssertionError):frame.preload(bad,bad,0)
    assert frame.forward_cursor.position==0 and frame.forward_cursor.active is None
    stream[0]=8
    with pytest.raises(AssertionError):frame.check_stream()
    stream[0]=7;current[0]=4
    with pytest.raises(AssertionError):frame.check_stream()
    with pytest.raises(AssertionError):m.Frame(torch,12288,SimpleNamespace(type='cuda',index=6),index=41)
