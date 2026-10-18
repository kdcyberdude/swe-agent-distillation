import math
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_marlin_resident_cache as worker


class Tensor:
    def __init__(self,shape,itemsize,device):self.shape,self.itemsize,self.device,self._version=shape,itemsize,device,0;self.dtype=str(itemsize)
    def stride(self):return tuple(math.prod(self.shape[i+1:]) for i in range(len(self.shape)))
    def storage_offset(self):return 0
    def data_ptr(self):return id(self)
    def numel(self):return math.prod(self.shape)
    def element_size(self):return self.itemsize


class RawOwner:
    def __init__(self):
        self.active=True;self.generation=0;self.device=SimpleNamespace(index=0)
        self.raw_items={};self.raw_bytes=0;self.loads=0;self.joins=[];self.fail_join=False;self.stream_id=0
        self.shapes={('immutable',s):(64,64) for s in ('q','k')}
        self.torch=SimpleNamespace(cuda=SimpleNamespace(current_device=lambda:0,current_stream=lambda _:SimpleNamespace(cuda_stream=self.stream_id,synchronize=self.join)))
        self.native=SimpleNamespace(_CPU_CACHE={},_native_prepared=self.prepared)
    def join(self):
        self.joins.append(self.raw_bytes)
        if self.fail_join:raise RuntimeError('pending stream join failed')
    def validate(self,row):assert row==spec(row['stem'])
    def prepared(self,row,device):
        for stem in set(row['group_stems']):
            n,k=self.shapes[row['path'],stem];values=(Tensor((n,k//8),4,device),Tensor((n,k//32),2,device))
            self.raw_items[row['path'],stem]=values,tuple(worker.parent.identity(t) for t in values)
            self.raw_bytes+=sum(t.numel()*t.element_size() for t in values);self.loads+=1
        n,k=row['group_shape']
        return Tensor((k//16,n*2),4,device),Tensor((k//32,n),2,device)


def spec(stem='q'):
    start=0 if stem=='q' else 64
    return dict(path='immutable',stem=stem,shape=(64,64),group_stems=('q','k','k'),group_shape=(192,64),output_slice=(start,start+64),layer=0)


@pytest.fixture
def setup(monkeypatch):
    owner=RawOwner()
    monkeypatch.setattr(worker.decoder,'tables',lambda torch,device:(Tensor((1024,),4,device),Tensor((64,),4,device)))
    def cache(cap=6912):
        result=worker.Cache(owner,[0],cap,3);owner.native._native_prepared=result;return result
    return owner,cache


def test_hot_forward_and_grouped_backward_reuse_prepared_only(setup,monkeypatch):
    owner,make=setup;cache=make();seen=[]
    monkeypatch.setattr(worker.decoder,'decode',lambda *args,**kwargs:seen.append(kwargs) or 'dense')
    first=cache(spec(),owner.device)
    assert owner.loads==2 and not owner.raw_items and owner.raw_bytes==0 and owner.joins==[4608]
    assert cache(spec('k'),owner.device) is first
    assert cache.decode(spec('k'))=='dense'
    assert seen==[dict(n=64,k=64,group_n=192,offset=64)]
    assert owner.loads==2 and cache.retired_raw_bytes==4608 and cache.retirements==1


def test_prepared_cap_rejects_before_original_raw_load(setup):
    owner,make=setup;cache=make(6911)
    with pytest.raises(AssertionError,match='cap'):cache(spec(),owner.device)
    assert owner.loads==0 and not cache.values and not owner.raw_items


def test_prepared_identity_generation_shape_and_stream_guards(setup):
    owner,make=setup;cache=make();prepared=cache(spec(),owner.device)
    prepared[0]._version+=1
    with pytest.raises(AssertionError,match='mutated'):cache(spec(),owner.device)
    prepared[0]._version-=1;owner.generation+=1
    with pytest.raises(AssertionError):cache(spec(),owner.device)
    owner.generation-=1;owner.shapes['immutable','k']=(128,64)
    with pytest.raises(AssertionError):cache(spec(),owner.device)
    owner.shapes['immutable','k']=(64,64);owner.stream_id=7
    with pytest.raises(AssertionError):cache(spec(),owner.device)


def binding_setup(monkeypatch,owner,cost=True):
    data={'operation':dict(native_CUDA_repack_and_BF16_word_semantics_passed=True,all_decode_cost_gates_passed=cost,
        job=dict(path='job',sha256='sha')),'job':dict(source_sha256={worker.decoder.__file__:'sha'})}
    monkeypatch.setattr(worker.vjp.base,'sha',lambda _: 'sha');monkeypatch.setattr(worker.vjp.base,'read',lambda p:data[p])
    class Function:
        backward=staticmethod(lambda *args:None)
    original=Function.__dict__['backward'];changed=staticmethod(lambda *args:None)
    monkeypatch.setattr(worker,'replacement',lambda policy,cache:(Function,original,changed))
    return Function,original,changed


def test_failed_native_preparation_join_retains_raw_prepared_and_hooks(setup,monkeypatch):
    owner,_=setup;function,original,changed=binding_setup(monkeypatch,owner);owner.fail_join=True
    with pytest.raises(RuntimeError,match='join failed'):
        with worker.binding(None,owner,[0],6912,rank=3,operation=dict(path='operation',sha256='sha')) as cache:
            cache(spec(),owner.device)
    assert cache.failed and worker.FAILED[-1] is cache and cache.values and cache.indices
    assert len(owner.raw_items)==2 and owner.raw_bytes==4608
    assert owner.native._native_prepared is cache and function.__dict__['backward'] is changed


def test_successful_close_joins_then_retires_prepared_tables_and_hooks(setup,monkeypatch):
    owner,_=setup;old=owner.native._native_prepared;function,original,_=binding_setup(monkeypatch,owner)
    with worker.binding(None,owner,[0],6912,rank=3,operation=dict(path='operation',sha256='sha')) as cache:cache(spec(),owner.device)
    assert owner.joins==[4608,0] and cache.closed and not cache.failed and not cache.values and cache.indices is None
    assert owner.native._native_prepared==old and function.__dict__['backward'] is original and cache.stats['restored']


def test_close_on_another_stream_retains_prepared_resources(setup,monkeypatch):
    owner,_=setup;binding_setup(monkeypatch,owner)
    with pytest.raises(AssertionError):
        with worker.binding(None,owner,[0],6912,rank=3,operation=dict(path='operation',sha256='sha')) as cache:
            cache(spec(),owner.device);owner.stream_id=7
    assert cache.failed and worker.FAILED[-1] is cache and cache.values and cache.indices
    assert not cache.closed and owner.native._native_prepared is cache


def test_failed_decode_cost_gate_rejects_before_table_or_owner_change(setup,monkeypatch):
    owner,_=setup;old=owner.native._native_prepared;binding_setup(monkeypatch,owner,cost=False)
    def forbidden(*args):raise RuntimeError('table allocation must not run')
    monkeypatch.setattr(worker.decoder,'tables',forbidden)
    with pytest.raises(AssertionError):
        with worker.binding(None,owner,[0],6912,rank=3,operation=dict(path='operation',sha256='sha')):pass
    assert owner.loads==0 and owner.native._native_prepared==old
