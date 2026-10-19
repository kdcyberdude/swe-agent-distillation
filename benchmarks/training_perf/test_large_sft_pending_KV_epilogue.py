"""CPU guards for pending-bank ownership and unchanged native traversal."""
from types import SimpleNamespace

from benchmarks.training_perf import large_sft_pending_KV_epilogue as candidate


def test_only_pending_product_storage_and_epilogue_change():
    source=candidate.source()
    assert source.count('_accumulate(torch,work')==2
    assert 'for start, end, key_start in blocks(total, window, reverse=backward)' in source
    assert 'dk, dv = _state' in source and 'count("outer_KV_adds", 2 * batch)' in source
    assert 'groupk =' not in source and 'groupv =' not in source
    compile(source,'pending_epilogue','exec')


def test_epilogue_uses_same_pending_tensor_and_fp32_output():
    calls=[];f32=object();bf16=object()
    destination=SimpleNamespace(dtype=f32,ndim=3,shape=(1,32212,512))
    left=SimpleNamespace(dtype=bf16,ndim=3,shape=(1,32212,2048))
    right=SimpleNamespace(dtype=bf16,ndim=3,shape=(1,2048,512))
    def add(*args,**kwargs):calls.append((args,kwargs));return kwargs['out']
    torch=SimpleNamespace(float32=f32,bfloat16=bf16,baddbmm=add)
    assert candidate.accumulate(torch,destination,left,right) is destination
    assert calls==[((destination,left,right),dict(beta=1,alpha=1,out_dtype=f32,out=destination))]


def test_provider_preserves_native_frame_and_joint_backend(monkeypatch):
    def operation():pass
    operation.__globals__['_joint']=object()
    frame=SimpleNamespace(backward_operation=operation,forward_operation=object(),pending=object())
    before=dict(vars(frame));core=object();layer=object()
    monkeypatch.setattr(candidate.parent,'provider',lambda *args:(core,frame))
    actual,value=candidate.provider(layer,object(),32212,object())
    assert actual is core and value is frame
    assert frame.forward_operation is before['forward_operation'] and frame.pending is before['pending']
    assert frame.backward_operation.__globals__['_joint'] is operation.__globals__['_joint']
    assert frame.backward_operation.__globals__['_accumulate'] is candidate.accumulate
