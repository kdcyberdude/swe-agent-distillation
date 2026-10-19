import inspect
from threading import Lock
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_twohelper_runtime as m
from benchmarks.training_perf.test_large_sft_single_KV_frame import Statistics
from benchmarks.training_perf.test_large_sft_global_setup_cache import provider_fixture


def test_native_forward_stores_only_heads_two_three_and_takes_them_in_original_order():
    cursor=SimpleNamespace(window=('forward',41))
    torch=SimpleNamespace(float32='FP32',int32='INT32',equal=lambda a,b:a is b)
    state=m.State(torch,cursor,12288,(2,3),32140);values=[Statistics() for _ in range(4)]
    for value in values:state.export(value,12032,256)
    assert list(state.values)==[(41,2,12032,256),(41,3,12032,256)]
    cursor.window=('backward',41)
    with state.compute(12288,2):
        assert state.take(12032,256) is values[3]
        assert state.take(12032,256) is values[2]
    state.finish();assert state.stored==state.consumed==2 and state.peer_fallbacks==0
    text=m.provider_source().replace('(2,3),32140','(0,1,2,3),32140',1).replace('self.context=stream.compute(total,2)','self.context=stream.compute(total,4)',1)
    assert text==m.static.high.single_frame.source()


def test_actual_static_constructor_and_reset_both_bind_owner_provider_and_fresh_twohead_state(monkeypatch):
    import torch
    constructor=m.static.original.__init__
    provider_fixture(monkeypatch,torch)
    monkeypatch.setattr(m.static.original,'__init__',constructor)
    monkeypatch.setattr(torch.cuda,'current_device',lambda:4)
    torch_device=torch.device('cuda',4)
    old=m.static.provider;old_reset=m.mixed.global_stage._global.provider
    fake=SimpleNamespace(rank=4,closed=True)
    with m.binding(4):
        monkeypatch.setattr(m,'CURRENT',fake)
        assert m.static.provider is m.mixed.global_stage._global.provider is m.owner_provider
        reset=m.mixed.global_stage._reset_frames
        assert reset.__globals__['fast'].global_layer.provider is m.owner_provider
        layer=SimpleNamespace(index=41,mode='candidate',alias_document=0,
            alias_site=SimpleNamespace(values=lambda *args:(object(),object())))
        _,frame=m.owner_provider(layer,torch,32140,torch_device)
        assert all(state.owned_heads==(2,3) and state.total==32140 for state in layer.statistics)
        closure=inspect.getclosurevars(type(frame).begin_backward).nonlocals
        assert closure['stream'] is layer.statistics[1] and closure['total']==32140
        step=inspect.getclosurevars(frame.backward_operation).nonlocals['step']
        assert frame.backward_operation.__globals__['_joint'] is step.__globals__['_joint']
        assert frame.pending is None and frame.device==torch_device and not torch.cuda.is_initialized()
    assert m.CURRENT is None and m.static.provider is old and m.mixed.global_stage._global.provider is old_reset


@pytest.mark.parametrize('rank',[1,4,5])
def test_original_native_release_guards_hold_same_helper_allocation_lock_and_restore(monkeypatch,rank):
    calls=[];context=SimpleNamespace(rank=rank,lock=Lock(),closed=True)
    def original(*args,**kwargs):
        assert context.lock.locked();calls.append((args,kwargs));return 19
    monkeypatch.setattr(m.mixed.GlobalLayer,'finish',original)
    monkeypatch.setattr(m.mixed,'retire_local_workspace',original)
    with m.binding(rank):
        monkeypatch.setattr(m,'CURRENT',context)
        assert m.mixed.GlobalLayer.finish('layer')==19
        assert m.mixed.retire_local_workspace('local')==19
    assert not context.lock.locked() and len(calls)==2
    assert m.mixed.GlobalLayer.finish is original and m.mixed.retire_local_workspace is original


def test_owner_waits_preload_ack_before_native_local_step_and_submits_before_local_work():
    # Inspect the small boundary that carries the VMM-lifetime proof, then test
    # its execution order without allocating tensors or a process group.
    events=[]
    context=m.Coordinator.__new__(m.Coordinator);context.preloads=[]
    class Request:
        def consume(self):
            from contextlib import contextmanager
            @contextmanager
            def consume():events.append('preload_ACK');yield ()
            return consume()
    context.preloads=[Request(),Request()];context.flush_preloads()
    assert events==['preload_ACK','preload_ACK'] and not context.preloads
    source=inspect.getsource(m.Coordinator.backward)
    assert source.index('self.flush_preloads()')<source.index('client.submit(wire.BACKWARD')<source.index('local=step(')<source.index('with request.consume()')
    context.closed=False;context.in_epoch=True;context.clients={};context.server=None
    with pytest.raises(AssertionError):context.close()


def test_physical_head_gradients_are_copied_once_and_native_pending_slice_is_preserved():
    import torch
    from contextlib import contextmanager
    total=32140;start=31744;length=total-start;events=[]
    q=torch.arange(32,dtype=torch.bfloat16).view(1,32,1,1).expand(1,32,length,512)
    incoming=torch.arange(32,dtype=torch.bfloat16).view(1,1,32,1).expand(1,length,32,512)
    k=torch.arange(4,dtype=torch.bfloat16).view(1,4,1,1).expand(1,4,total,512);v=k
    pending=tuple(torch.zeros(1,4,1,1).expand(1,4,total,512) for _ in range(2))
    frame=SimpleNamespace(k=k,v=v,pending=pending,alias_document=0,total=total)
    context=m.Coordinator.__new__(m.Coordinator)
    context.in_epoch=True;context.rank=4;context.epoch=1;context.preloads=[];context.registered={};context.torch=torch;context.backward_packets=0
    class Client:
        def __init__(self,helper):self.helper=helper
        def submit(self,op,**kwargs):
            assert op==m.wire.BACKWARD and kwargs['doc']==0 and kwargs['index']==47
            events.append(('submit',self.helper));head=m.wire.HEADS[self.helper];payload=kwargs['values']
            @contextmanager
            def consume():
                events.append(('reply',self.helper))
                yield payload[0]+100,torch.full((1,1,length,512),200+head,dtype=q.dtype),torch.full((1,1,length,512),180+head,dtype=q.dtype)
            return SimpleNamespace(consume=consume)
    context.clients={helper:Client(helper) for helper in (1,5)}
    def native(_torch,local_q,local_k,local_v,window,local_incoming,**kwargs):
        events.append(('native',))
        assert local_q.shape[1]==local_incoming.shape[2]==16 and local_k.shape[1]==local_v.shape[1]==2
        assert all(actual.data_ptr()==original[:,2:].data_ptr() for actual,original in zip(kwargs['_state'],pending))
        dk=torch.arange(202,204,dtype=q.dtype).view(1,2,1,1).expand(1,2,length,512)
        dv=torch.arange(182,184,dtype=q.dtype).view(1,2,1,1).expand(1,2,length,512)
        return local_q+100,dk,dv
    result=context.backward(47,frame,native,(torch,q,k,v,None,incoming),dict(_state=pending,_start=start,_end=total))
    assert events==[('submit',1),('submit',5),('native',),('reply',1),('reply',5)]
    assert torch.equal(result[0],q+100)
    for value,first in zip(result[1:],(200,180)):
        expected=torch.arange(first,first+4,dtype=q.dtype).view(1,4,1,1).expand_as(value)
        assert torch.equal(value,expected)
    assert context.backward_packets==1 and frame.pending is pending and not torch.cuda.is_initialized()


def test_model_client_uses_permanent_reply_banks_and_drops_inputs_before_network_wait():
    # The generated code's filename identifies this module, so inspect the
    # reconstructed immutable function rather than relying on source lines.
    import dis
    code=next(value for value in m.Client.submit.__code__.co_consts if getattr(value,'co_name',None)=='exchange')
    operations=list(dis.get_instructions(code))
    clear=next(i for i,row in enumerate(operations) if row.opname=='STORE_DEREF' and row.argval=='values')
    network=next(i for i,row in enumerate(operations) if row.opname in ('LOAD_METHOD','LOAD_ATTR') and row.argval=='send')
    assert clear<network and 'reply_buffers' in code.co_names
    assert m.Client.submit.__globals__['shapes'] is m.wire.shapes
    assert 'reply_stream' in m.Client.submit.__code__.co_names
