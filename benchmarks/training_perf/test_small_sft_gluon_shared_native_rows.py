"""Native64 row geometry and untouched lane layouts before offline compilation."""
try:
    from . import small_sft_gluon_shared_native_rows as candidate
    from . import test_small_sft_gluon_query as launch
except ImportError:
    import small_sft_gluon_shared_native_rows as candidate
    import test_small_sft_gluon_query as launch


def test_native_rows_ragged_shared_KV(monkeypatch):
    monkeypatch.setattr(launch, 'candidate', candidate)
    launch.test_ragged_shared_key_launch_preserves_strides(monkeypatch, expected_grid=(504,8))
    source = candidate.source()
    assert 'gl.BlockedLayout([1,4],[1,32],[8,1],[1,0])' in source
    assert 'gl.NVMMADistributedLayout([2,0],[1,8],[16,8])' in source
    assert 'gl.NVMMADistributedLayout([2,0],[2,4],[16,8])' in source


def test_wrong_heads_rejected(monkeypatch):
    monkeypatch.setattr(launch, 'candidate', candidate)
    launch.test_wrong_heads_rejected_before_allocation()
