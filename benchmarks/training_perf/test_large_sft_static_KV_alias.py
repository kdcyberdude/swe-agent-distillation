import hashlib
from types import SimpleNamespace
import weakref

import pytest

from benchmarks.training_perf import large_sft_static_KV_alias as m
from benchmarks.training_perf import large_sft_static_KV_alias_probe as probe


def mapping():return [list(range(16)),list(range(16,21))+list(range(15,4,-1)),list(range(16))]


class Stream:
    def __init__(self):self.waits=[]
    def wait_event(self,event):self.waits.append(event)


def test_partial_page_stays_owned_and_reuse_orders_pending_reader():
    r=m.Replay(mapping());stream=Stream();r.begin()
    for start in range(0,32212,1024):r.write(0,start,min(start+1024,32212),stream)
    for start in range(0,10240,1024):r.write(1,start,start+1024,stream)
    with pytest.raises(AssertionError,match='still live'):r.write(1,10240,11264,stream)
    assert not stream.waits and r.prefix[1]==10240
    r.begin_backward(0);done=SimpleNamespace(query=lambda:False)
    r.retire(0,31744,32212,done);r.owned((0,0,15))
    with pytest.raises(AssertionError,match='still live'):r.write(1,10240,11264,stream)
    r.retire(0,30720,31744,done)
    with pytest.raises(AssertionError,match='Stale'):r.owned((0,0,15))
    r.write(1,10240,11264,stream)
    assert stream.waits==[done] and r.pending_reuses==r.reuses==1
    r.owned((0,1,5));assert r.peak==21
    with pytest.raises(AssertionError,match='Stale'):r.owned((0,0,15))
    with pytest.raises(AssertionError):r.begin()


def test_skipped_forward_and_reverse_blocks_or_unowned_prefix_are_rejected():
    r=m.Replay(mapping());stream=Stream();r.begin()
    with pytest.raises(AssertionError):r.write(0,1024,2048,stream)
    with pytest.raises(AssertionError):r.begin_backward(0)
    r.write(0,0,1024,stream)
    with pytest.raises(AssertionError,match='Stale'):r.check_prefix(1,1024)
    for start in range(1024,32212,1024):r.write(0,start,min(start+1024,32212),stream)
    r.begin_backward(0)
    with pytest.raises(AssertionError):r.read(0,30720,31744)
    assert r.prefix[0]==32212
    with pytest.raises(AssertionError):r.finish(0)
    with pytest.raises(AssertionError):m.validate_mapping([list(range(16))]*3)


class Driver:
    CUdevice_attribute=SimpleNamespace(CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED=1)
    CUmemAllocationType=SimpleNamespace(CU_MEM_ALLOCATION_TYPE_PINNED=1)
    CUmemLocationType=SimpleNamespace(CU_MEM_LOCATION_TYPE_DEVICE=1)
    CUmemAllocationGranularity_flags=SimpleNamespace(CU_MEM_ALLOC_GRANULARITY_MINIMUM=1)
    CUmemAccess_flags=SimpleNamespace(CU_MEM_ACCESS_FLAGS_PROT_READWRITE=3)
    def __init__(self):self.maps={};self.handles=set();self.released=[];self.freed=False
    def CUmemAllocationProp(self):return SimpleNamespace(location=SimpleNamespace())
    def CUmemAccessDesc(self):return SimpleNamespace()
    def cuDeviceGetAttribute(self,*_):return (0,1)
    def cuMemGetAllocationGranularity(self,*_):return (0,m.PAGE)
    def cuMemAddressReserve(self,size,*_):assert size==m.ARENA;return (0,8*m.HEAD)
    def cuMemCreate(self,size,*_):
        assert size==m.PAGE;handle=len(self.handles);self.handles.add(handle);return (0,handle)
    def cuMemMap(self,address,size,offset,handle,flags):
        assert address not in self.maps and size==m.PAGE and offset==flags==0 and handle in self.handles
        self.maps[address]=dict(handle=handle,access=0);return (0,)
    def cuMemGetAccess(self,location,address):return (0,self.maps[address]['access'])
    def cuMemSetAccess(self,address,size,access,count):
        assert size==m.PAGE and count==1 and access[0].flags==3;self.maps[address]['access']=3;return (0,)
    def cuMemUnmap(self,address,size):assert size==m.PAGE;del self.maps[address];return (0,)
    def cuMemRelease(self,handle):assert not self.maps;self.released.append(handle);return (0,)
    def cuMemAddressFree(self,address,size):
        assert not self.maps and set(self.released)==self.handles and size==m.ARENA;self.freed=True;return (0,)


def test_static_alias_mappings_and_cleanup_keep_storage_alive_until_safe():
    driver=Driver();p=m.Pages(driver,mapping());assert len(driver.maps)==384 and len(driver.handles)==168
    assert p.physical_bytes==336*2**20
    for doc,row in enumerate(mapping()):
        for page,slot in enumerate(row):
            for head in range(8):assert driver.maps[p.address(doc,page,head)]==dict(handle=slot*8+head,access=3)
    array=m.Array(p.address(2));p.exports.append(weakref.ref(array));calls=len(p.calls)
    with pytest.raises(AssertionError,match='reads are still pending'):p.close([SimpleNamespace(query=lambda:False)])
    with pytest.raises(AssertionError,match='views remain live'):p.close([SimpleNamespace(query=lambda:True)])
    assert len(p.calls)==calls and len(driver.maps)==384
    del array;p.close([SimpleNamespace(query=lambda:True)])
    assert p.physical_bytes==0 and driver.freed and len(driver.released)==168


def test_probe_plan_rejects_source_drift_training_and_expanded_caps(tmp_path):
    f=tmp_path/'source';f.write_text('fixed')
    p=dict(mode='static_KV_alias',updates=0,physical_gpu=2,worker_seconds=180,GPU_cap_bytes=12*2**30,
        host_cap_bytes=12*2**30,physical_bytes=m.PHYSICAL,passes=2,page_mapping=mapping(),
        source_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest()})
    assert probe.validate_plan(p) is p
    for key,value in [('updates',1),('physical_gpu',6),('passes',3),('GPU_cap_bytes',13*2**30),('physical_bytes',m.PHYSICAL+m.PAGE)]:
        with pytest.raises(AssertionError):probe.validate_plan({**p,key:value})
    f.write_text('changed')
    with pytest.raises(AssertionError):probe.validate_plan(p)
