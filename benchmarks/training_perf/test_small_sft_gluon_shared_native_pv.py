"""Retain original ragged/shared-KV contracts with distinct PV layout."""
try:
    from . import small_sft_gluon_shared_native_pv as candidate
    from . import test_small_sft_gluon_query as contracts
except ImportError:
    import small_sft_gluon_shared_native_pv as candidate
    import test_small_sft_gluon_query as contracts


def test_shared_native_pv_ragged_strides(monkeypatch):
    monkeypatch.setattr(contracts, 'candidate', candidate)
    contracts.test_ragged_shared_key_launch_preserves_strides(monkeypatch)


def test_shared_native_pv_wrong_heads(monkeypatch):
    monkeypatch.setattr(contracts, 'candidate', candidate)
    contracts.test_wrong_heads_rejected_before_allocation()
