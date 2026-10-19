from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_static_KV_stage as module
from benchmarks.training_perf import large_sft_document_stage as documents


def test_constructor_shares_site_and_selects_document_before_frame_allocation(monkeypatch):
    site=object();calls=[];pools={};KV_pools={59:site}
    def initialize(self,*args,**kwargs):
        assert self.alias_site is site and self.alias_document==2
        calls.append(kwargs)
    monkeypatch.setattr(module,'_initialize',initialize)
    layer=module.GlobalLayer('torch','policy',59,'native',32212,'positions',
        pools=pools,KV_pools=KV_pools,mapping=[],document=2)
    assert layer.alias_document==2 and calls==[dict(pools=pools,document=2,GPU_MLP=False)]


def test_actual_initializer_and_reset_route_to_alias_provider(monkeypatch):
    assert module._initialize.__globals__['attention'] is module.attention
    assert module.Stage.reset.__globals__['reset_frames'] is module._reset_frames
    assert module._reset_frames.__globals__['fast'].global_layer.provider is module.attention.provider
    common=object();pool=SimpleNamespace(copy_stream=common);site=object();calls=[]
    def initialize(self,torch,policy,index,native,total,positions,*,GPU_MLP=False):
        assert _global_provider is module.attention.provider
        assert self.alias_site is site and self.alias_document==1
        self.values=values.Cache(torch,'device','unused',GPU_MLP=GPU_MLP)
    monkeypatch.setattr(module.packing.GlobalLayer,'__init__',initialize)
    monkeypatch.setattr(module.local,'select_pool',lambda *args:pool)
    def cache(torch,device,stream,**kwargs):
        calls.append(kwargs);return SimpleNamespace(stream=stream)
    monkeypatch.setattr(module.local.cache,'Cache',cache)
    layer=module.GlobalLayer('torch','policy',59,'native',32101,'positions',
        pools={},KV_pools={59:site},mapping=[],document=1)
    assert layer.stream is common and calls==[dict(pool=pool,document=1)]


def test_recycle_updates_active_document_before_reset_without_touching_live_neighbor():
    calls=[]
    def state(doc):
        return SimpleNamespace(values=SimpleNamespace(closed=True,leases={},document=doc),alias_document=doc,
            frame=SimpleNamespace(release_alias_views=lambda:calls.append(('release',doc))))
    states=[state(0),state(1)];active=[0]
    execution=object.__new__(module.Stage);execution.layers=[documents.Layer(states,active)]
    def reset(total,positions):
        assert states[0].alias_document==states[0].values.document==2
        assert states[1].alias_document==states[1].values.document==1
        calls.append(('reset',total,positions))
    execution.reset=reset
    execution.recycle(32212,'positions',2)
    assert calls==[('release',0),('reset',32212,'positions')]
    states[0].values.leases[0]=object()
    with pytest.raises(AssertionError):execution.recycle(32212,'positions',0)
    assert states[0].alias_document==2 and len(calls)==2
