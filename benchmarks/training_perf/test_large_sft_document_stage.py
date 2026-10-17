from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_document_stage as candidate


class Frame:
    def __init__(self,document):self.document=document
    def forward(self):return self.document


class Stage:
    def __init__(self,document,torch,policy,native,module,parameter):
        self.torch,self.policy,self.native=torch,policy,native
        frame=Frame(document)
        self.layers=[SimpleNamespace(index=0,module=module,frame=frame,values=object(),mode='control',calls=0)]
        self.rows=[(parameter,)]

    @contextmanager
    def binding(self):
        layer=self.layers[0]
        assert not hasattr(self.native,'callback')
        self.native.callback=lambda:layer.frame.forward()
        try:yield self
        finally:del self.native.callback

    def forward(self,value,start):
        layer=self.layers[0];layer.mode='forward';layer.calls+=1
        return value,self.native.callback(),start

    def begin_backward(self):self.layers[0].mode='backward'

    def backward(self,start,value,parameters):
        assert parameters[0] is self.rows[0][0]
        assert self.layers[0].mode=='backward'
        return value,self.native.callback(),start

    def finish(self):return dict(document=self.native.callback(),calls=self.layers[0].calls)


def executions():
    torch=object();policy=object();native=SimpleNamespace();module=object();parameter=object()
    return [Stage(doc,torch,policy,native,module,parameter) for doc in (0,1)]


def test_installed_callback_follows_document_without_rebinding_or_reparenting_frame():
    states=executions();execution=candidate.Stage(states);value=object()
    frames=[state.layers[0].frame for state in states]
    with execution.binding():
        callback=states[0].native.callback
        assert execution.call(0,'forward',value,31744)==(value,0,31744)
        execution.call(0,'begin_backward')
        assert execution.call(1,'forward',value,0)==(value,1,0)
        assert states[0].layers[0].mode=='backward' and states[1].layers[0].mode=='forward'
        assert execution.call(0,'backward',31744,value,states[0].rows[0])==(value,0,31744)
        execution.call(1,'begin_backward')
        assert execution.call(1,'backward',0,value,states[1].rows[0])==(value,1,0)
        assert states[0].native.callback is callback
        assert execution.call(1,'finish')==dict(document=1,calls=1)
        assert execution.call(0,'finish')==dict(document=0,calls=1)
    assert not hasattr(states[0].native,'callback') and execution.finished=={0,1}
    assert all(state.layers[0].frame is frame for state,frame in zip(states,frames))


def test_switch_rejects_nested_calls_closed_document_and_unclosed_scope():
    states=executions();execution=candidate.Stage(states)
    with pytest.raises(AssertionError,match='Both document lifetimes'):
        with execution.binding():
            execution.busy=True
            with pytest.raises(AssertionError):execution.call(1,'begin_backward')
            execution.busy=False
            execution.call(0,'finish')
            with pytest.raises(AssertionError):execution.call(0,'forward',object(),0)
    assert not execution.bound and not execution.busy and not hasattr(states[0].native,'callback')


def test_actual_shared_native_binding_routes_attention_projection_and_MLP_to_active_state(monkeypatch):
    from types import MethodType
    import torch
    from benchmarks.training_perf import large_sft_token_stage as native_stage
    @contextmanager
    def scope(*args,**kwargs):yield
    monkeypatch.setattr(native_stage.fast.local.qkv,'binding',scope)
    monkeypatch.setattr(native_stage.fast.local.mlp,'binding',scope)
    def attention(self,value):return ALL_ATTENTION_FUNCTIONS.get_interface()(value)
    module=SimpleNamespace(self_attn=SimpleNamespace(),mlp=SimpleNamespace(
        _original_forward=lambda self,value:value+10,forward=lambda value:value+20))
    module.self_attn.forward=MethodType(attention,module.self_attn)
    original_attention=module.self_attn.forward;original_MLP=module.mlp.forward
    original_projection=lambda value,spec:value+100
    native=SimpleNamespace(_native_forward=original_projection);policy=object();parameter=object()
    class ActualBindingStage(Stage):
        @contextmanager
        def binding(self):
            with native_stage.binding(torch,self.policy,self.native,self.layers):yield self
        def forward(self,value,start):
            layer=self.layers[0]
            return (layer.module.self_attn.forward(value),
                self.native._native_forward(value,dict(layer=0,stem='o_proj')),
                layer.module.mlp.forward(value))
        def finish(self):return self.layers[0].frame.document
    states=[ActualBindingStage(doc,torch,policy,native,module,parameter) for doc in (0,1)]
    for doc,state in enumerate(states):
        layer=state.layers[0];layer.mode='replay';layer.saved_fields={}
        layer.fields={kind:torch.tensor([7.+doc]) for kind in native_stage.fast.local.KINDS.values()}
        layer.projection_reuses={kind:0 for kind in native_stage.fast.local.KINDS.values()}
        layer.interface=lambda value,_layer=layer:value+_layer.frame.forward()
    execution=candidate.Stage(states)
    with execution.binding():
        for doc in (0,1,0,1):
            result=execution.call(doc,'forward',torch.tensor([1.]),0)
            assert [value.item() for value in result]==[1.+doc,7.+doc,11.]
        assert [state.layers[0].projection_reuses['O'] for state in states]==[2,2]
        assert execution.call(0,'finish')==0 and execution.call(1,'finish')==1
    assert native._native_forward is original_projection
    assert module.self_attn.forward is original_attention and module.mlp.forward is original_MLP
