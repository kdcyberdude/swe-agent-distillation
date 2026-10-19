from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_async_escape_codec as m
from benchmarks.training_perf import large_sft_async_escape_probe as probe


def test_changes_preserve_native_integer_codec_and_decoding():
    source=m.encode_source()
    assert '.item()' not in source and '.cpu()' not in source and 'synchronize' not in source
    assert "torch._assert_async(prefix[-1] <= escaped" in source
    assert source.index('torch._assert_async')<source.index('kernel.pack')
    assert 'escape_capacity_blocks=escaped' in source and 'escaped_blocks=escaped' not in source
    assert 'live&escape[:,None]&(ordinal[:,None]<CAPACITY)' in m.kernel_source()
    assert m.decode is m.parent.decode
    assert m.kernels.__wrapped__.__globals__['__file__']==m.__file__
    with pytest.raises(AssertionError):m.replace('changed',[('expected','different')])


def test_only_GPU4_dispatches_and_failure_restores_original_encoder(monkeypatch):
    calls=[]
    def original(torch,value):calls.append(('native',value.device.index));return 'native'
    def candidate(torch,value):calls.append(('candidate',value.device.index));return 'candidate'
    monkeypatch.setattr(m.parent,'encode',original);monkeypatch.setattr(m,'encode',candidate)
    with pytest.raises(RuntimeError):
        with m.binding() as proof:
            for rank in range(6):
                assert m.parent.encode(None,SimpleNamespace(device=SimpleNamespace(index=rank)))==('candidate' if rank==4 else 'native')
            raise RuntimeError('restore')
    assert m.parent.encode is original and proof['restored'] and proof['encodes']==1
    assert calls==[('candidate' if rank==4 else 'native',rank) for rank in range(6)]


def test_fixed_escape_region_cannot_overlap_the_original_map():
    for tokens in (1,334,357,396,413,1024):
        n=tokens*48384;blocks=n//128;capacity=(blocks+3)//4
        header=n*3//2+capacity*64;allocated=header+blocks*4
        assert n%128==0 and header<allocated
        assert n*3//2+(capacity-1)*64+63==header-1
        # Native storage has at least1.5N+4B/block. The ceiling costs<64B.
        assert allocated-(n*3//2+blocks*4)<=n//8+64


@pytest.mark.parametrize('change',[dict(physical_gpu=2),dict(GPU_GiB=4)])
def test_probe_rejects_other_GPU_or_raised_resource_budget(change):
    plan=dict(physical_gpu=4,GPU_UUIDs=['uuid']*6,tokens=[334,357,396,413,1024],escape_capacity_divisor=4,
        worker_seconds=180,host_GiB=8,GPU_GiB=2,updates=0)
    assert probe.validate_plan(plan) is plan
    with pytest.raises(AssertionError):probe.validate_plan({**plan,**change})
