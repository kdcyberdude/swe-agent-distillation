import inspect
import textwrap
from types import FunctionType,SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_shared_mixed_stage as m
from benchmarks.training_perf.large_sft_document_stage import Layer


def test_constructor_routes_local_codec_and_global_alias_states_with_shared_pools(monkeypatch):
    calls=[];pools={};KV_pools={};mapping=[list(range(16))]*6;device=object()
    torch=SimpleNamespace(cuda=SimpleNamespace(current_device=lambda:3),device=lambda *args:device)
    monkeypatch.setattr(m,'host_pool',lambda *args:calls.append(('host',args[3],args[4],args[5])))
    monkeypatch.setattr(m.memory,'Site',lambda *args:SimpleNamespace(pages=SimpleNamespace(mapping=mapping,device_index=3)))
    parameter=SimpleNamespace(requires_grad=True)
    def layer(*args,**kwargs):
        calls.append(('layer',args[2],args[5],kwargs))
        return SimpleNamespace(module=SimpleNamespace(parameters=lambda:[parameter]))
    monkeypatch.setattr(m,'GlobalLayer',layer);monkeypatch.setattr(m.local,'LocalLayer',layer)
    stage=m.Stage(torch,'policy',(4,5,6),'native',32140,{True:'global',False:'local'},
        pools=pools,KV_pools=KV_pools,mapping=mapping,host_slots=39,document=0,GPU_MLP=(4,))
    assert [c for c in calls if c[0]=='host']==[('host',4,True,39),('host',5,False,39),('host',6,False,39)]
    rows=[c for c in calls if c[0]=='layer']
    assert [(c[1],c[2]) for c in rows]==[(4,'local'),(5,'global'),(6,'local')]
    assert rows[0][3]['GPU_MLP'] and not rows[2][3]['GPU_MLP']
    assert rows[1][3]['KV_pools'] is KV_pools and set(KV_pools)=={5}
    assert stage.rows==[(parameter,)]*3 and m.Stage.reset is m.global_stage.Stage.reset
    with pytest.raises(AssertionError):m.Stage(torch,'policy',(4,5,6),'native',32140,{},
        pools=pools,KV_pools=KV_pools,mapping=mapping,host_slots=39,document=0,GPU_MLP=(5,))


def test_recycle_changes_all_active_owners_before_reset_and_releases_only_global_views():
    calls=[]
    def state(index,doc):return SimpleNamespace(index=index,values=SimpleNamespace(closed=True,leases={},document=doc),
        alias_document=doc,frame=SimpleNamespace(release_alias_views=lambda:calls.append((index,doc))))
    states=[[state(index,doc) for doc in (0,1,2)] for index in (4,5,6)];active=[0]
    stage=object.__new__(m.Stage);stage.layers=[Layer(row,active) for row in states]
    def reset(total,positions):
        assert all(row[0].values.document==3 and row[1].values.document==1 and row[2].values.document==2 for row in states)
        assert states[1][0].alias_document==3
        calls.append(('reset',total,positions))
    stage.reset=reset;stage.recycle(32142,'positions',3)
    assert calls==[(5,0),('reset',32142,'positions')]
    states[0][0].values.leases[0]=object()
    with pytest.raises(AssertionError):stage.recycle(32078,'positions',4)
    assert len(calls)==2 and states[1][0].alias_document==3


def test_host_capacity_uses_actual_slot_count_and_rejects_incompatible_reuse(monkeypatch):
    calls=[];device=object();pools={};fields=m.local.cache.values.ROOT
    elements=1024*sum(width for _,width in fields)
    raw=SimpleNamespace(untyped_storage=lambda:'storage')
    torch=SimpleNamespace(bfloat16='bf16',empty=lambda size,**kwargs:(calls.append((size,kwargs)),raw)[1],
        cuda=SimpleNamespace(Stream=lambda device:SimpleNamespace(device=device)))
    def views(torch,storage,width,count):
        assert storage=='storage' and width==elements
        return [SimpleNamespace(numel=lambda:elements) for _ in range(count)]
    monkeypatch.setattr(m.local.ownership,'independent_views',views)
    monkeypatch.setattr(m.local.ownership,'Slots',lambda views,stream:SimpleNamespace(values=views,copy_stream=stream))
    pool=m.host_pool(torch,device,pools,4,True,35)
    assert pool is m.host_pool(torch,device,pools,4,True,35)
    assert calls==[(35*elements,dict(dtype='bf16',pin_memory=True))]
    with pytest.raises(AssertionError):m.host_pool(torch,device,pools,4,True,40)


def test_finish_checks_local_lookahead_and_global_no_lookahead_after_native_gates(monkeypatch):
    monkeypatch.setattr(m.local.parent.Stage,'finish',lambda self:dict(original_native_gates=True))
    monkeypatch.setattr(m,'retire_local_workspace',lambda layer:dict(index=layer.index))
    stage=object.__new__(m.Stage)
    stage.layers=[SimpleNamespace(index=index,values=SimpleNamespace(closed=True,leases={},root_reads=reads))
        for index,reads in ((4,31),(5,0),(6,31))]
    assert stage.finish()['original_native_gates']
    stage.layers[0].values.root_reads=30
    with pytest.raises(AssertionError):stage.finish()


def test_local_retirement_requires_closed_cursors_and_distinguishes_allocator_rounding():
    memory=dict(requested=0,allocated=0);closed=[False]
    class Tensor:
        def __init__(self,count,dtype,size):
            self.count,self.dtype,self.size=count,dtype,size
            self.allocated=((count*size+511)//512)*512
            memory['requested']+=count*size;memory['allocated']+=self.allocated
        def numel(self):return self.count
        def element_size(self):return self.size
        def __del__(self):memory['requested']-=self.count*self.size;memory['allocated']-=self.allocated
    def finish():assert closed[0]
    frame=SimpleNamespace(q=Tensor(10,'bf16',2),go=Tensor(20,'bf16',2),
        statistics=tuple(Tensor(count,'fp32',4) for count in (3,4,5)),
        forward_cursor=SimpleNamespace(finish=finish),ring=SimpleNamespace(cursor=SimpleNamespace(finish=finish)))
    torch=SimpleNamespace(bfloat16='bf16',float32='fp32',cuda=SimpleNamespace(
        memory_allocated=lambda:memory['allocated'],memory_stats=lambda:{'requested_bytes.all.current':memory['requested']}))
    layer=SimpleNamespace(index=4,values=SimpleNamespace(closed=True,leases={}),frame=frame,torch=torch)
    with pytest.raises(AssertionError):m.retire_local_workspace(layer)
    assert memory==dict(requested=108,allocated=2560) and frame.q is not None
    closed[0]=True;proof=m.retire_local_workspace(layer)
    assert proof['finished_local_requested_bytes_released']==108 and proof['finished_local_allocated_bytes_released']==2560
    assert frame.q is frame.go is frame.statistics is None and memory==dict(requested=0,allocated=0)


def test_global_finish_preserves_native_gates_and_requires_exact_requested_release(monkeypatch):
    source=m.global_finish_source()
    for before,after,count in reversed(m.GLOBAL_FINISH_SEAMS):source=source.replace(after,before,count)
    assert source==textwrap.dedent(inspect.getsource(m.global_stage.parent.GlobalLayer.finish))
    assert m.GlobalLayer.__init__ is m.global_stage.GlobalLayer.__init__
    memory=dict(requested=0,allocated=0)
    class Tensor:
        dtype='fp32'
        def __init__(self,count):self.count=count;memory['requested']+=count*4;memory['allocated']+=512
        def numel(self):return self.count
        def element_size(self):return 4
        def __del__(self):memory['requested']-=self.count*4;memory['allocated']-=512
    def joint(backend):
        def call():return backend
        return call
    operation=FunctionType((lambda:None).__code__,{'_joint':joint(SimpleNamespace(__name__='sft_single_BF16_high_PDS'))})
    frame=SimpleNamespace(backward_cursor=SimpleNamespace(finish=lambda:None),context=None,
        backward_operation=operation,pending=(Tensor(10),Tensor(20)))
    layer=object.__new__(m.GlobalLayer);layer.frame=frame;layer.values=SimpleNamespace(root_reads=0,leases={})
    layer.torch=SimpleNamespace(float32='fp32',cuda=SimpleNamespace(memory_allocated=lambda:memory['allocated'],
        memory_stats=lambda:{'requested_bytes.all.current':memory['requested']}))
    monkeypatch.setattr(m.global_stage.parent.packing.GlobalLayer,'finish',lambda self:dict(original_native_gates=True))
    proof=layer.finish()
    assert proof['original_native_gates'] and proof['finished_FP32_pending_bytes_released']==120
    assert proof['finished_FP32_allocated_bytes_released']==1024 and proof['pending_release_uses_requested_bytes']
    assert frame.pending is None and memory==dict(requested=0,allocated=0)
