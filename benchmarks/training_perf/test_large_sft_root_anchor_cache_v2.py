from contextlib import contextmanager
from types import SimpleNamespace
import pytest
from benchmarks.training_perf import large_sft_root_anchor_cache_v2 as m


def test_copy_waits_for_allocator_reuse_and_retains_destination_on_write_stream():
    calls=[];active=['compute'];events=[]
    class Tensor:
        def __init__(self,n):self.n=n;self._version=0
        def __getitem__(self,key):return Tensor(key.stop-(key.start or 0))
        def view(self,*shape):return self
        def copy_(self,source,**kwargs):assert active[0]=='copy';calls.append('write');return self
        def record_stream(self,stream):calls.append('record_'+stream.name)
    class Event:
        def __init__(self):self.id=len(events);events.append(self)
        def record(self,stream):calls.append(('event',self.id,stream.name))
    compute=SimpleNamespace(name='compute')
    copy=SimpleNamespace(name='copy',wait_event=lambda e:calls.append(('wait',e.id)))
    @contextmanager
    def stream(s):active[0]=s.name;yield;active[0]='compute'
    def empty(n,**kwargs):assert active[0]=='compute';calls.append('allocate');return Tensor(n)
    torch=SimpleNamespace(bfloat16='BF16',empty=empty,cuda=SimpleNamespace(current_stream=lambda d:compute,Event=Event,stream=stream))
    root=SimpleNamespace(torch=torch,device='cuda',stream_check=lambda:None,size=lambda start,state:397,
        data={},copied={},row=lambda value,ready:dict(value=value,ready=ready),observe=lambda:None)
    state=SimpleNamespace(check=lambda start:Tensor(397*59136),root_index=21,host_fields=m.parent.host_fields(20,21,False),
        stream=copy,leases={0:'lease'},pool=SimpleNamespace(read_enqueued=lambda *args:calls.append('read_enqueued')))
    m.read_host(root,state,0,['gate','up'])
    assert calls.index('allocate')<calls.index(('event',0,'compute'))<calls.index(('wait',0))<calls.index('write')
    assert calls.index('write')<calls.index(('event',1,'copy'))<calls.index('record_copy')
    assert root.copied==dict(gate=397*21504*2,up=397*21504*2) and set(root.data)=={(21,0,'gate'),(21,0,'up')}


def test_additional_allocator_binding_restores_methods_on_exception():
    original=m.parent.Roots.read_host;initialize=m.parent.Roots.__init__
    with pytest.raises(RuntimeError):
        with m.binding() as proof:raise RuntimeError('restore')
    assert proof['restored'] and m.parent.Roots.read_host is original and m.parent.Roots.__init__ is initialize
