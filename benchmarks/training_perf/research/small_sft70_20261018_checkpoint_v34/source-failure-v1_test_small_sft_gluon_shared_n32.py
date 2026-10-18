"""Preserve the native M64 ragged/shared-KV boundary and complete contractions."""
try:
    from . import small_sft_gluon_shared_n32 as candidate
    from . import test_small_sft_gluon_query as launch
except ImportError:
    import small_sft_gluon_shared_n32 as candidate
    import test_small_sft_gluon_query as launch


def test_ragged_shared_key_launch(monkeypatch):
    monkeypatch.setattr(launch,'candidate',candidate)
    launch.test_ragged_shared_key_launch_preserves_strides(monkeypatch,expected_grid=(504,8))
    source = candidate.source()
    assert 'gl.NVMMADistributedLayout([2,0],[4,2],[16,8])' in source
    assert 'gl.NVMMADistributedLayout([2,0],[1,8],[16,8])' in source
    assert 'for start in range(0,gl.minimum(T,(block+1)*64),32):' in source
    assert source.count('score = mma_v2(')==4
    assert sum(source.count(f'n{i} = mma_v2(') for i in range(4))==4
    assert 'gl.full((64,32),0.,gl.float32,mma)' in source


def test_wrong_heads_rejected(monkeypatch):
    monkeypatch.setattr(launch,'candidate',candidate)
    launch.test_wrong_heads_rejected_before_allocation()
