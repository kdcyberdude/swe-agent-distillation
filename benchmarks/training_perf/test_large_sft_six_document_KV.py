from types import SimpleNamespace
import weakref

import pytest

from benchmarks.training_perf import large_sft_six_document_KV as m
from benchmarks.training_perf.test_large_sft_static_KV_alias import Driver as OriginalDriver,Stream


class Driver(OriginalDriver):
    def __init__(self):super().__init__();self.devices=[]
    def cuDeviceGet(self,index):self.devices.append(index);return (0,index)
    def cuDeviceGetAttribute(self,attribute,device):assert self.devices==[device];return (0,1)
    def cuMemAddressReserve(self,size,*_):assert size==m.ARENA;return (0,8*m.HEAD)
    def cuMemCreate(self,size,prop,flags):
        assert prop.location.id==self.devices[0]
        return super().cuMemCreate(size,prop,flags)
    def cuMemAddressFree(self,address,size):
        assert not self.maps and set(self.released)==self.handles and size==m.ARENA
        self.freed=True;return (0,)


@pytest.mark.parametrize('device,count',[(2,21),(5,16)])
def test_all_six_maps_allocate_on_explicit_device_and_cleanup_every_resource(device,count):
    mapping=[[(doc*3+p)%count for p in range(16)] for doc in range(6)]
    d=Driver();pages=m.Pages(d,mapping,device)
    assert d.devices==[device] and pages.prop.location.id==device
    assert len(d.maps)==768 and len(d.handles)==8*count and pages.physical_bytes==count*16*2**20
    for doc,row in enumerate(mapping):
        for p,slot in enumerate(row):
            for h in range(8):assert d.maps[pages.address(doc,p,h)]==dict(handle=slot*8+h,access=3)
    owner=m.alias.Array(pages.address(5));pages.exports.append(weakref.ref(owner));calls=len(pages.calls)
    with pytest.raises(AssertionError,match='reads are still pending'):pages.close([SimpleNamespace(query=lambda:False)])
    with pytest.raises(AssertionError,match='views remain live'):pages.close([SimpleNamespace(query=lambda:True)])
    assert len(pages.calls)==calls
    del owner;pages.close([SimpleNamespace(query=lambda:True)])
    assert d.freed and pages.physical_bytes==0 and len(d.released)==8*count


def test_invalid_colors_documents_and_excluded_device_are_rejected_before_driver_calls():
    mapping=[list(range(16)) for _ in range(6)]
    assert m.slots(mapping)==16
    for bad in (mapping[:5],mapping+[mapping[0]],[list(range(1,17)) for _ in range(6)],[[0]*16]*6):
        with pytest.raises(AssertionError):m.slots(bad)
    d=Driver()
    with pytest.raises(AssertionError):m.Pages(d,mapping,6)
    assert not d.devices


def test_export_uses_owning_runtime_ordinal_and_keeps_owner_alive():
    d=Driver();pages=m.Pages(d,[list(range(16)) for _ in range(6)],5)
    calls=[];device=object()
    def as_tensor(owner,*,device):
        calls.append((owner,device))
        return SimpleNamespace(device=device,data_ptr=lambda:pages.address(4),stride=lambda:(m.HEAD//2,512,1))
    torch=SimpleNamespace(cuda=SimpleNamespace(current_device=lambda:5),device=lambda name,index:device,as_tensor=as_tensor)
    value=pages.tensor(torch,4)
    assert calls[0][1] is device and pages.exports[0]() is calls[0][0] and value.device is device
    torch.cuda.current_device=lambda:0
    with pytest.raises(AssertionError):pages.tensor(torch,4)


def test_actual_natural_lengths_keep_all_original_ownership_and_event_logic():
    for name in ('write','begin_backward','read'):
        assert getattr(m.Replay,name).__code__ is getattr(m.alias.Replay,name).__code__
        assert getattr(m.Replay,name).__globals__['TOTALS']==m.TOTALS
    mapping=[list(range(16)) for _ in range(6)]
    ledger=m.Replay(mapping);stream=Stream();done=SimpleNamespace(query=lambda:False)
    for cycle in range(2):
        ledger.begin()
        for doc,total in enumerate(m.TOTALS):
            for start in range(0,total,1024):ledger.write(doc,start,min(start+1024,total),stream)
            ledger.begin_backward(doc)
            for start in reversed(range(0,total,1024)):ledger.retire(doc,start,min(start+1024,total),done)
            ledger.finish(doc)
        assert ledger.prefix==[0]*6 and ledger.mode==['closed']*6 and not ledger.live
    assert ledger.acquires==ledger.releases==192 and ledger.reuses==ledger.pending_reuses==176
    assert len(stream.waits)==176 and m.provider is m.parent.provider
