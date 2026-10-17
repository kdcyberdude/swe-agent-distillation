"""Native arithmetic and reduction order must survive the pointwise seams."""
from types import SimpleNamespace
import pytest
from benchmarks.training_perf import large_sft_native_pack_forward as forward
from benchmarks.training_perf import large_sft_native_pack_attention as combined
from benchmarks.training_perf import large_sft_native_chunk_probe as native


def test_exact_native_source_inverse_and_unchanged_matmul_softmax():
    source,_,_=native.provider_sources()
    changed=forward.transform(source)
    assert 'torch.mm(a,b,out_dtype=torch.float32)' in changed
    assert changed.count('.softmax(dim=-1)')==source.count('.softmax(dim=-1)')
    assert 'for head in range(0,32,groups):' in changed
    for before,after in reversed(forward.SEAMS):changed=changed.replace(after,before,1)
    assert changed==source
    with pytest.raises(ValueError):forward.transform(source.replace('high = a.to(torch.bfloat16)','high = a.half()'))


def test_forward_and_backward_dispatch_remain_separate(monkeypatch):
    calls=[]
    def fw(*args):calls.append(('forward',args));return 'Y'
    def bw(*args):calls.append(('backward',args));return ('dQ','dK','dV')
    native=SimpleNamespace(forward=fw,ledger={})
    backward=SimpleNamespace(vjp=bw)
    monkeypatch.setattr(combined.forward,'create',lambda *args,**kwargs:native)
    monkeypatch.setattr(combined.backward,'create',lambda *args,**kwargs:backward)
    provider=combined.create(None,enabled=True)
    assert provider.forward(1,2,3,None)=='Y'
    assert provider.vjp(1,2,3,4,None)==('dQ','dK','dV')
    assert calls==[('forward',(1,2,3,None)),('backward',(1,2,3,4,None))]


def test_explicit_admission():
    with pytest.raises(ValueError):forward.create(None)
    with pytest.raises(ValueError):combined.create(None)
