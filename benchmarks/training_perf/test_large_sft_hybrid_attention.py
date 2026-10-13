"""Verify dispatch contract without invoking GPU math."""
import pytest
from types import SimpleNamespace
from benchmarks.training_perf import large_sft_hybrid_attention as hybrid


def test_hybrid_dispatch_and_fill_restoration(monkeypatch):
    calls = []
    setting = SimpleNamespace(fill_uninitialized_memory=True)
    torch = SimpleNamespace(utils=SimpleNamespace(deterministic=setting))
    flags = lambda: [True, False, False, False, False]
    def fw(*args):
        assert setting.fill_uninitialized_memory is False
        calls.append(("forward", args))
        forward.ledger["fused_forward_calls"] += 1
        return "Y"
    def bw(*args):
        calls.append(("vjp", args))
        return "dQ", "dK", "dV"
    forward = SimpleNamespace(forward=fw, flags=flags,
        ledger=dict(fused_forward_calls=0), fused_ledger={})
    backward = SimpleNamespace(vjp=bw, validate="validate", flags=flags,
        ledger={}, packing_ledger={})
    monkeypatch.setattr(hybrid.fused, "create", lambda *args, **kwargs: forward)
    monkeypatch.setattr(hybrid.accurate, "create", lambda *args, **kwargs: backward)
    core = hybrid.create(torch, enabled=True)
    assert core.forward("Q", "K", "V", 1024) == "Y"
    assert setting.fill_uninitialized_memory is True
    assert core.vjp("Q", "K", "V", "gO", 1024) == ("dQ", "dK", "dV")
    assert calls == [("forward", ("Q", "K", "V", 1024)), ("vjp", ("Q", "K", "V", "gO", 1024))]
    assert core.ledger["local_forward"] == 1
    assert core.ledger["fused_forward_calls"] == 1
    assert core.validate == "validate"
    assert not core.numerical_qualified


def test_explicit_admission():
    with pytest.raises(ValueError, match="admission"):
        hybrid.create(None)
