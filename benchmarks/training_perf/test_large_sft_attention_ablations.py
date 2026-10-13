from types import SimpleNamespace
import hashlib
import json
from pathlib import Path
import pytest
from benchmarks.training_perf import large_sft_fused_fw_native_bw_attention as a
from benchmarks.training_perf import large_sft_native_fw_joined_bw_attention as b


def backend(name,calls):
    def forward(*args): calls.append((name,'forward',args));return name+' output'
    def vjp(*args): calls.append((name,'vjp',args));return name+' gradients'
    return SimpleNamespace(forward=forward,vjp=vjp,ledger={},validate=lambda *args:None,
                          flags=lambda:[True,False,False,False,False])


@pytest.mark.parametrize('module,fw,bw',[(a,'candidate','native'),(b,'native','candidate')])
def test_dispatch_incoming_and_flags_unchanged(monkeypatch,module,fw,bw):
    calls=[];native=backend('native',calls);candidate=backend('candidate',calls)
    monkeypatch.setattr(a,'providers',lambda torch:(native,candidate))
    result=module.create(None,enabled=True)
    q,k,v,go,window=object(),object(),object(),object(),1024
    assert result.forward(q,k,v,window)==fw+' output'
    assert result.vjp(q,k,v,go,window)==bw+' gradients'
    assert calls==[(fw,'forward',(q,k,v,window)),(bw,'vjp',(q,k,v,go,window))]
    assert result.flags()==[True,False,False,False,False]
    assert result.ledger['ablation_forward_calls']==result.ledger['ablation_backward_calls']==1
    assert not result.numerical_qualified and not result.training_integration_ready
    with pytest.raises(ValueError):module.create(None)


def test_all_upstream_source_bytes_pinned():
    raw=a.UPSTREAMS.read_bytes();assert hashlib.sha256(raw).hexdigest()==a.UPSTREAMS_SHA
    pins=json.loads(raw);assert len(pins)==14
    for name,digest in pins.items():assert hashlib.sha256((a.HERE/name).read_bytes()).hexdigest()==digest
    assert len(set(a.LENGTHS))==len(a.LENGTHS)
