"""Preserve ragged/shared-KV strides, complete QK/PV and four-warp launch."""
import inspect

try:
    from . import small_sft_gluon_two_blocks as candidate
    from . import test_small_sft_gluon_query as launch
except ImportError:
    import small_sft_gluon_two_blocks as candidate
    import test_small_sft_gluon_query as launch


def test_ragged_shared_key_launch(monkeypatch):
    source = inspect.getsource(launch.test_ragged_shared_key_launch_preserves_strides)
    before = 'dict(num_warps=8,num_stages=1,enable_fp_fusion=False)'
    assert source.count(before)==1
    scope = {**vars(launch),'candidate':candidate}
    exec(compile(source.replace(before,'dict(num_warps=4,num_stages=1,enable_fp_fusion=False)',1),__file__+':launch','exec'),scope)
    scope['test_ragged_shared_key_launch_preserves_strides'](monkeypatch)
    source = candidate.source()
    assert 'for start in range(0,gl.minimum(T,(block+1)*32),32):' in source
    assert source.count('score = mma_v2(')==4
    assert sum(source.count(f'n{i} = mma_v2(') for i in range(4))==4
    assert 'gl.full((32,32),0.,gl.float32,mma)' in source
    assert 'gl.NVMMADistributedLayout([2,0],[2,2],[16,8])' in source
    assert 'gl.NVMMADistributedLayout([2,0],[1,4],[16,8])' in source


def test_wrong_heads_rejected(monkeypatch):
    monkeypatch.setattr(launch,'candidate',candidate)
    launch.test_wrong_heads_rejected_before_allocation()
