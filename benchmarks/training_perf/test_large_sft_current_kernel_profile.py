import pytest
from types import SimpleNamespace

from benchmarks.training_perf import large_sft_current_kernel_profile as profile


def test_identical_worker_and_enclosing_original_cache_transport_bindings():
    assert profile._worker.__code__ is profile.parent._worker.__code__
    assert profile._worker.__globals__['_record_stage_profile'] is profile.record_profile
    assert profile._rank.__code__ is profile.parent.rank_main.__code__
    assert profile._rank.__globals__['_worker'] is profile._worker
    assert profile.main.__globals__['rank_main'] is profile.rank_main
    assert profile.POLICY==dict(rank=3,repetition=1,record_shapes=False,with_stack=False,
        profile_memory=False,with_flops=False,activities=['CPU','CUDA'],
        CPU_document=2,CPU_backward_starts=list(range(24*1024,32*1024,1024)))
    assert profile.make_execution.__code__ is profile.parent.make_execution.__code__
    assert profile.make_execution.__globals__['training'].Overlap is profile.Overlap
    assert profile._worker.__globals__['_make_execution'] is profile.make_execution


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


def test_CPU_collection_is_bounded_to_eight_packets_and_closes_on_failure(monkeypatch):
    import sys
    calls=[]
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(profiler=SimpleNamespace(ProfilerActivity=SimpleNamespace(CPU='CPU'))))
    monkeypatch.setattr(profile,'PROFILER',SimpleNamespace(toggle_collection_dynamic=lambda enabled,activity:calls.append(enabled)))
    monkeypatch.setattr(profile,'ACTIVE',True);monkeypatch.setattr(profile,'CPU_ENABLED',False);monkeypatch.setattr(profile,'WINDOWS',0)
    def timed(self,phase,document,start,end,operation,*args):
        assert profile.CPU_ENABLED==(phase=='backward' and document==2 and start in profile.POLICY['CPU_backward_starts'])
        return operation(*args)
    monkeypatch.setattr(profile.parent.Overlap,'timed',timed)
    overlap=object.__new__(profile.Overlap);overlap.repetition=1
    for document in range(6):
        for phase in ('forward','backward'):
            for start in range(0,32768,1024):overlap.timed(phase,document,start,start+1024,lambda:None)
    assert profile.WINDOWS==8 and calls==[True,False]*8 and not profile.CPU_ENABLED
    def failure():raise RuntimeError('failed packet')
    with pytest.raises(RuntimeError):overlap.timed('backward',2,24*1024,25*1024,failure)
    assert not profile.CPU_ENABLED and calls[-2:]==[True,False]


def test_historical_mount_revalidation_keeps_inode_size_mtime_and_header_strict(tmp_path):
    import hashlib
    import struct
    path=tmp_path/'weights.safetensors';header=b'{}';path.write_bytes(struct.pack('<Q',len(header))+header)
    stat=path.stat();record=dict(path=str(path),stat=[stat.st_dev-1,stat.st_ino,stat.st_size,stat.st_mtime_ns],
        bytes=stat.st_size,header_sha256=hashlib.sha256(header).hexdigest())
    diagnostics=profile.parent.parent.diagnostics;original=diagnostics.verify_checkpoint;code=original.__code__
    with profile.legacy_mount_validation():
        actual=diagnostics.verify_checkpoint(record)
        assert original(record)==actual
        assert actual['stat']==[stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]
        with pytest.raises(AssertionError):diagnostics.verify_checkpoint({**record,'stat':[stat.st_dev-1,stat.st_ino+1,stat.st_size,stat.st_mtime_ns]})
        with pytest.raises(AssertionError):diagnostics.verify_checkpoint({**record,'header_sha256':'0'*64})
    assert diagnostics.verify_checkpoint is original and original.__code__ is code and record['stat'][0]==stat.st_dev-1
