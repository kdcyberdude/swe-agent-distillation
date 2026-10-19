"""Preserve M64N64 launch, full QK/PV equations and four fragment orders."""
try:
    from . import small_sft_gluon_shared_key_first as candidate
    from . import test_small_sft_gluon_query as launch
except ImportError:
    import small_sft_gluon_shared_key_first as candidate
    import test_small_sft_gluon_query as launch


def test_ragged_shared_key_launch(monkeypatch):
    monkeypatch.setattr(launch,'candidate',candidate)
    launch.test_ragged_shared_key_launch_preserves_strides(monkeypatch,expected_grid=(504,8))
    source = candidate.source()
    assert 'for start in range(0,gl.minimum(T,(block+1)*64),64):' in source
    assert source.count('key = key_fragment(')==4
    assert sum(source.count(f'n{i} = mma_v2(') for i in range(4))==4
    for index,offset in enumerate((0,128,256,384)):
        assert f'key = key_fragment(K,start,head,T,KS,KH,{offset})\n        score = mma_v2(q{index}.load(gl.DotOperandLayout(0,mma,2)),key,score)' in source
    assert 'gl.full((64,64),0.,gl.float32,mma)' in source


def test_wrong_heads_rejected(monkeypatch):
    monkeypatch.setattr(launch,'candidate',candidate)
    launch.test_wrong_heads_rejected_before_allocation()
