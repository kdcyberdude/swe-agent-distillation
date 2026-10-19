import hashlib
from types import SimpleNamespace
import weakref

import pytest

from benchmarks.training_perf import large_sft_VMM_canary as m


def pool():
    p=m.Pages.__new__(m.Pages)
    p.base=8*m.HEAD;p.live={};p.exports={};p.generations=[0,0]
    p.handles=[list(range(8)),list(range(8,16))];p.physical_bytes=m.PHYSICAL
    p.prop=SimpleNamespace(location='device0');p.access='RW';p.calls=[];mapped={}
    def call(name,*args):
        p.calls.append((name,args))
        if name=='cuMemMap':
            assert args[0] not in mapped;mapped[args[0]]=0
        elif name=='cuMemGetAccess':return mapped[args[1]]
        elif name=='cuMemSetAccess':mapped[args[0]]=3
        elif name=='cuMemUnmap':del mapped[args[0]]
    p.call=call;return p


class Owner:pass


def test_pending_reads_and_live_storage_aliases_cannot_be_retired():
    p=pool();lease=p.map(0,0,15);calls=len(p.calls)
    with pytest.raises(AssertionError,match='reads are still pending'):
        p.retire(lease,SimpleNamespace(query=lambda:False))
    assert len(p.calls)==calls and p.live[0]==lease
    owner=Owner();p.exports[0].append(weakref.ref(owner))
    with pytest.raises(AssertionError,match='storage views remain live'):
        p.retire(lease,SimpleNamespace(query=lambda:True))
    assert len(p.calls)==calls
    del owner;p.retire(lease,SimpleNamespace(query=lambda:True))
    assert not p.live and len(p.calls)==calls+8
    assert all(name=='cuMemUnmap' and args[1]==m.PAGE for name,args in p.calls[calls:])


def test_reused_virtual_address_needs_fresh_access_and_rejects_old_generation():
    p=pool();old=p.map(0,0,0);p.retire(old,SimpleNamespace(query=lambda:True));new=p.map(0,3,0)
    assert p.address(old)==p.address(new) and old.generation+1==new.generation
    with pytest.raises(AssertionError,match='Stale'):p.owned(old)
    p.owned(new)
    assert sum(name=='cuMemSetAccess' for name,_ in p.calls)==16
    with pytest.raises(AssertionError):p.map(1,6,0)
    with pytest.raises(AssertionError):p.close()


def test_page_views_and_complete_unmap_ranges_stay_inside_reserved_arena():
    p=pool();ranges=[]
    for doc in range(3):
        for page in (0,15):
            lease=m.Lease(0,1,doc,page)
            array=m.Array(p.address(lease)).__cuda_array_interface__
            assert array['shape']==(8,2048,512) and array['strides']==(m.HEAD,1024,2)
            assert array['typestr']=='<i2' and array['data']==(p.address(lease),False)
            for head in range(8):
                start=p.address(lease,head);assert p.base<=start<start+m.PAGE<=p.base+m.ARENA
                ranges.append((start,start+m.PAGE))
    ranges.sort();assert all(a[1]<=b[0] for a,b in zip(ranges,ranges[1:]))
    p.close();assert p.physical_bytes==0
    assert sum(name=='cuMemRelease' for name,_ in p.calls)==16
    assert p.calls[-1]==('cuMemAddressFree',(p.base,m.ARENA))


def test_plan_rejects_source_drift_training_or_expanded_resources(tmp_path):
    source=tmp_path/'source.py';source.write_text('fixed')
    plan=dict(mode='VMM_canary',updates=0,physical_gpu=2,worker_seconds=180,
        GPU_cap_bytes=12*2**30,host_cap_bytes=12*2**30,physical_page_bytes=m.PAGE,
        physical_bytes=m.PHYSICAL,documents=6,idle_busy_rounds=12,
        source_sha256={str(source):hashlib.sha256(source.read_bytes()).hexdigest()})
    assert m.validate_plan(plan) is plan
    for key,value in [('updates',1),('physical_gpu',6),('physical_page_bytes',m.PAGE*2),('GPU_cap_bytes',13*2**30)]:
        with pytest.raises(AssertionError):m.validate_plan({**plan,key:value})
    source.write_text('drift')
    with pytest.raises(AssertionError):m.validate_plan(plan)
