from types import SimpleNamespace
import pytest
import torch
from benchmarks.training_perf import large_sft_decode_cache as candidate
from benchmarks.training_perf import large_sft_group2_cache_run as worker


def test_exact_cache_eviction_versions_and_original_native_vjp_lease_are_preserved():
    calls=[]
    def decode(q,scales):calls.append(1);return (q.float()*scales).bfloat16()
    owner=SimpleNamespace(decode_weight=decode,generation=1)
    backend=SimpleNamespace(owner=owner,local=SimpleNamespace(layers=[3]),clear_prepared=lambda:None)
    weights=SimpleNamespace(backend=backend,cursor=SimpleNamespace(stage='inner_backward',window=('backward',2)),
        epoch=2,enter_layer=lambda i:None,failed=False)
    q=torch.arange(16).reshape(4,4).int();s=torch.ones(4,4).bfloat16()
    with candidate.binding(weights,enabled=True) as stats:
        first=owner.decode_weight(q,s);second=owner.decode_weight(q,s)
        assert first is second and len(calls)==1
        torch.testing.assert_close(first,decode(q,s),atol=0,rtol=0)
        weights.enter_layer(2);backend.local.layers=[2]
        third=owner.decode_weight(q,s);assert third is not second
        backend.clear_prepared();fourth=owner.decode_weight(q,s);assert fourth is not third
        q.add_(1);fifth=owner.decode_weight(q,s)
        torch.testing.assert_close(fifth,(q.float()*s).bfloat16(),atol=0,rtol=0)
    assert stats['restored'] and stats['hits']==1 and owner.decode_weight is decode


def test_no_cache_call_outside_original_weight_lease():
    owner=SimpleNamespace(decode_weight=lambda *a:None,generation=1)
    backend=SimpleNamespace(owner=owner,local=SimpleNamespace(layers=[]),clear_prepared=lambda:None)
    weights=SimpleNamespace(backend=backend,cursor=SimpleNamespace(stage='inner_backward',window=('backward',2)),
        epoch=2,enter_layer=lambda i:None,failed=False)
    with candidate.binding(weights,enabled=True):
        with pytest.raises(AssertionError):owner.decode_weight(torch.ones(1),torch.ones(1))


def test_cache_worker_keeps_source_inverse(monkeypatch):
    monkeypatch.setenv('LOCAL_RANK','2')
    f=worker.make_run(dict(norm_native_reductions=False,saved_decoders_per_group={str(i):2 for i in range(6)}),SimpleNamespace(),object())
    assert f.sft600_source_inverse_verified
