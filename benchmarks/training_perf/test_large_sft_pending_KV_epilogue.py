"""CPU guards for pending-bank ownership and unchanged native traversal."""
from types import SimpleNamespace
import pytest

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


def test_fp64_rejects_outliers_and_zero_leakage_even_when_norm_passes(monkeypatch):
    from benchmarks.training_perf import large_sft_pending_KV_probe as probe
    selections=[];metric=dict(passed=True,significant_outlier_count=0,exact_zero_row_leakage_count=0)
    def reference(*args):selections.append(args[-2]);return {name:0 for name in ('Y','gQ','gK','gV')}
    monkeypatch.setattr(probe.capture,'capture_reference',reference)
    monkeypatch.setattr(probe.capture.numeric,'select_samples',lambda *args:SimpleNamespace(to=lambda device:0))
    monkeypatch.setattr(probe.capture,'operation_errors',lambda *args:dict(metric))
    q=SimpleNamespace(shape=(1,32,32212,512),device=object())
    values={name:None for name in ('forward','dq','dk','dv')}
    assert set(probe.fp64(None,q,None,None,None,values,[0,3]))=={'0','3'}
    assert selections[1]['query_heads']==list(range(24,32)) and selections[1]['kv_heads']==[3]
    for key in ('significant_outlier_count','exact_zero_row_leakage_count'):
        metric[key]=1
        with pytest.raises(AssertionError,match='Original FP64/outlier gate'):probe.fp64(None,q,None,None,None,values,[0])
        metric[key]=0


def test_comparison_counts_gradient_changes_but_requires_same_forward_and_stats():
    import torch
    from benchmarks.training_perf import large_sft_pending_KV_probe as probe
    native={name:torch.ones((1,1,3,2),dtype=torch.bfloat16) for name in ('forward','dq','dk','dv')}
    native['statistics']={(0,0,3):torch.ones((3,2))}
    actual={key:({k:v.clone() for k,v in value.items()} if isinstance(value,dict) else value.clone()) for key,value in native.items()}
    actual['dk'][0,0,0,0]=2
    assert probe.compare(torch,native,actual)['dk']['changed_BF16_words']==1
    actual['statistics'][0,0,3][0,0]=2
    with pytest.raises(AssertionError):probe.compare(torch,native,actual)
