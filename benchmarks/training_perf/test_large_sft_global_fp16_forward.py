from types import SimpleNamespace
import pytest
from benchmarks.training_perf import large_sft_global_fp16_forward as candidate


def test_only_global_forward_changes_and_vjp_identity_stays_fixed(monkeypatch):
    calls=[];backward=object()
    monkeypatch.setattr(candidate.parent,'create',lambda *a,**k:SimpleNamespace(vjp=backward,
        forward=lambda *a:calls.append('native')))
    monkeypatch.setattr(candidate.fused,'create',lambda *a,**k:SimpleNamespace(forward=lambda *a:calls.append('fp16')))
    core=candidate.create(None,enabled=True)
    core.forward(1,2,3,1024);core.forward(1,2,3,None)
    assert calls==['native','fp16'] and core.vjp is backward


def test_global_fp16_requires_explicit_admission():
    with pytest.raises(ValueError):candidate.create(None)
