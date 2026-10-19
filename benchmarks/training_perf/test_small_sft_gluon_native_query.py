"""Original operands/strides and native64-row launch boundary."""
try:
    from . import small_sft_gluon_native_query as candidate
    from . import test_small_sft_gluon_query as contracts
except ImportError:
    import small_sft_gluon_native_query as candidate
    import test_small_sft_gluon_query as contracts


def test_native_query_ragged_strides(monkeypatch):
    monkeypatch.setattr(contracts,'candidate',candidate)
    contracts.test_ragged_shared_key_launch_preserves_strides(monkeypatch,expected_grid=(504,8))


def test_native_query_wrong_heads(monkeypatch):
    monkeypatch.setattr(contracts,'candidate',candidate)
    contracts.test_wrong_heads_rejected_before_allocation()
