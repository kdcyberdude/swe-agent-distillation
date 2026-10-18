"""Exercise the shared-query launch boundary with the original contract cases."""
try:
    from . import small_sft_gluon_shared_query as candidate
    from . import test_small_sft_gluon_query as contracts
except ImportError:
    import small_sft_gluon_shared_query as candidate
    import test_small_sft_gluon_query as contracts


def test_shared_query_ragged_strides(monkeypatch):
    monkeypatch.setattr(contracts,'candidate',candidate)
    contracts.test_ragged_shared_key_launch_preserves_strides(monkeypatch)


def test_shared_query_wrong_heads(monkeypatch):
    monkeypatch.setattr(contracts,'candidate',candidate)
    contracts.test_wrong_heads_rejected_before_allocation()
