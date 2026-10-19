import pytest

from benchmarks.training_perf import large_sft_current_kernel_profile as profile


def test_identical_worker_and_enclosing_original_cache_transport_bindings():
    assert profile._worker.__code__ is profile.parent._worker.__code__
    assert profile._worker.__globals__['_record_stage_profile'] is profile.record_profile
    assert profile._rank.__code__ is profile.parent.rank_main.__code__
    assert profile._rank.__globals__['_worker'] is profile._worker
    assert profile.main.__globals__['rank_main'] is profile.rank_main
    assert profile.POLICY==dict(rank=3,repetition=1,record_shapes=False,with_stack=False,
        profile_memory=False,with_flops=False,activities=['CPU','CUDA'])


def test_original_hooks_restored_and_inherited_attributes_removed_on_failure():
    class Parent:
        def matmul(self,*args):return args
        def decode(self,*args):return args
    class Cache(Parent):pass
    original=profile.parent.parent.resident.Cache
    profile.parent.parent.resident.Cache=Cache
    try:
        with pytest.raises(RuntimeError):
            with profile.owner_annotations():
                assert len(profile.RESTORES)==2 and 'matmul' in vars(Cache)
                assert Cache().matmul(1,2)==(1,2) and Cache().decode(3)==(3,)
                raise RuntimeError('bounded simulated failure')
        assert not profile.RESTORES and 'matmul' not in vars(Cache) and 'decode' not in vars(Cache)
        assert Cache.matmul is Parent.matmul and Cache.decode is Parent.decode
    finally:profile.parent.parent.resident.Cache=original


def test_only_gpu3_first_measured_update_is_captured_after_warmup(monkeypatch):
    calls=[]
    monkeypatch.setattr(profile,'start',lambda scope:calls.append(('start',scope['repetition'])))
    monkeypatch.setattr(profile,'stop',lambda scope:calls.append(('stop',scope['repetition'])))
    monkeypatch.setitem(profile.parent._worker.__globals__,'_record_stage_profile',
        lambda scope:calls.append(('original',scope['rank'],scope['repetition'])))
    for rank in range(6):
        for repetition in range(3):profile.record_profile(dict(rank=rank,repetition=repetition))
    assert calls.count(('start',0))==calls.count(('stop',1))==1
    assert calls.index(('start',0))>calls.index(('original',3,0))
    assert calls.index(('stop',1))<calls.index(('original',3,1))
    assert sum(c[0]=='original' for c in calls)==18
