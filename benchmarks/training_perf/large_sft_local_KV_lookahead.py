"""Native frozen-QKV lookahead for the two-block local K/V ring.

Prepare previous K/V from retained roots, then reuse those frozen projection
outputs in that block's actual autograd replay. Keep original LoRA/norm/RoPE
and OwnerFixedBase VJPs. Operation validation defaults to checking every reused
base output against native; those debug calls are not a performance result.
"""
from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace

try:
    from . import large_sft_token_pipeline_layers as parent
    from . import large_sft_local_KV_ring as ring
    from .large_sft_stage_prepared import identity
except ImportError:
    import large_sft_token_pipeline_layers as parent
    import large_sft_local_KV_ring as ring
    from large_sft_stage_prepared import identity

BASES=('q_proj','k_proj','v_proj')


def constructor():
    fast=parent.stage.fast
    source=fast.local.attention.replace(fast.constructor_source(False),[
        ('native,total,position_embeddings):','native,total,position_embeddings,*,GPU_MLP=False):',1),
        ('self.values=values.Cache(torch,device,self.stream)',
         'self.values=values.Cache(torch,device,self.stream,GPU_MLP=GPU_MLP)',1),
    ])
    attention=SimpleNamespace(**{**vars(fast.local.attention),'Frame':ring.Frame,'forward_source':ring.forward_source})
    namespace={**vars(fast.local),'attention':attention}
    exec(compile(source,__file__+':local_ring_constructor','exec'),namespace)
    return namespace['__init__']


_initialize=constructor()


class Layer(parent.LocalLayer):
    def __init__(self,*args,GPU_MLP=False,verify_native_base=True):
        _initialize(self,*args,GPU_MLP=GPU_MLP)
        self.verify_native_base=verify_native_base
        self.preparing=False;self.current_base=None;self.prepared_base=None
        self.lookahead_prepares=self.base_captures=self.base_hits=self.base_checks=self.fresh_base_outputs=0
        self.stub_O=self.extra_root_bytes=0;self.extra_events=[]

    @contextmanager
    def binding(self):
        with super().binding():
            original=self.native._native_forward
            def projection(inputs,spec):
                if spec['layer']!=self.index:return original(inputs,spec)
                kind=spec['stem'].split('.')[-1]
                if self.preparing:
                    if kind=='o_proj':
                        self.stub_O+=1
                        return self.torch.zeros((*inputs.shape[:-1],5376),device=inputs.device,dtype=inputs.dtype)
                    assert kind in BASES and kind not in self.prepared_base
                    result=original(inputs,spec)
                    self.prepared_base[kind]=dict(value=result.detach(),stamp=identity(result),
                        descriptor=deepcopy(spec),input_geometry=(tuple(inputs.shape),tuple(inputs.stride()),inputs.dtype,inputs.device))
                    self.base_captures+=1;return result
                if self.mode!='replay' or kind not in BASES:return original(inputs,spec)
                if self.current_base is None:
                    self.fresh_base_outputs+=1;return original(inputs,spec)
                assert self.current_base['start']==self.start
                row=self.current_base['values'].pop(kind)
                assert row['descriptor']==spec and identity(row['value'])==row['stamp'],'Cached native QKV changed'
                assert row['input_geometry']==(tuple(inputs.shape),tuple(inputs.stride()),inputs.dtype,inputs.device)
                if self.verify_native_base:
                    expected=original(inputs,spec)
                    assert self.torch.equal(row['value'].view(self.torch.int16),expected.view(self.torch.int16)), 'Lookahead native base bytes differ'
                    self.base_checks+=1
                self.base_hits+=1;return row['value']
            self.native._native_forward=projection
            try:yield self
            finally:
                assert self.native._native_forward is projection
                self.native._native_forward=original

    def parameter_versions(self):
        return tuple((name,id(p),p._version) for name,p in self.module.named_parameters())

    def begin_backward(self):
        super().begin_backward()
        assert self.current_base is None and not self.preparing
        self.parameters_stamp=self.parameter_versions()
        self.position_stamp=tuple(identity(value) for value in self.positions)
        self.host_version=self.values.host._version
        self.expected_start=((self.total-1)//1024)*1024

    def previous_root(self,start):
        assert self.host_version==self.values.host._version
        length=min(1024,self.total-start);width=self.values.host_width
        source=self.values.host.narrow(0,start*width,length*5376).view(1,length,5376)
        with self.torch.cuda.stream(self.values.stream):
            root=source.to(self.values.device,non_blocking=True)
            ready=self.torch.cuda.Event();ready.record(self.values.stream)
        current=self.torch.cuda.current_stream(self.values.device);current.wait_event(ready)
        root.record_stream(current);self.extra_events.append(ready);self.extra_root_bytes+=root.numel()*2
        return root

    def prepare(self,start):
        assert not self.preparing and start>=0
        root=self.previous_root(start);self.prepared_base={};self.preparing=True
        old_interface=self.interface
        captured=[]
        def interface(module,q,k,v,mask,dropout=0.,scaling=1.,**_kwargs):
            assert module is self.module.self_attn and mask is None and dropout==0 and scaling==1
            assert not captured
            self.frame.publish(k,v,start);captured.append(True)
            return self.torch.zeros_like(q.transpose(1,2),memory_format=self.torch.contiguous_format),None
        self.interface=interface
        try:
            with self.torch.no_grad():
                normalized=self.module.input_layernorm(root)
                end=start+root.shape[1]
                self.module.self_attn(normalized,position_embeddings=tuple(value[:,start:end] for value in self.positions),
                    shared_kv_states={},attention_mask=None)
            assert captured and set(self.prepared_base)==set(BASES)
            self.lookahead_prepares+=1
            return dict(start=start,values=self.prepared_base)
        finally:
            self.interface=old_interface;self.preparing=False;self.prepared_base=None

    def backward(self,start,incoming,parameters):
        assert start==self.expected_start and self.parameter_versions()==self.parameters_stamp
        assert tuple(identity(value) for value in self.positions)==self.position_stamp
        assert self.host_version==self.values.host._version
        previous=self.prepare(start-1024) if start else None
        result=super().backward(start,incoming,parameters)
        assert self.current_base is None or not self.current_base['values']
        self.current_base=previous;self.expected_start-=1024
        return result

    def finish(self):
        report=super().finish()
        assert self.expected_start==-1024 and self.current_base is None and not self.preparing
        assert self.lookahead_prepares==self.stub_O==31
        assert self.base_captures==self.base_hits==93 and self.fresh_base_outputs==3
        assert self.base_checks==(93 if self.verify_native_base else 0)
        assert len(self.extra_events)==31 and all(event.query() for event in self.extra_events)
        report['native_QKV_lookahead']=dict(prepares=self.lookahead_prepares,base_captures=self.base_captures,
            base_hits=self.base_hits,base_debug_native_checks=self.base_checks,fresh_base_outputs=self.fresh_base_outputs,
            discarded_O_stubs=self.stub_O,extra_root_H2D_bytes=self.extra_root_bytes,
            KV_ring_bytes=self.frame.k.numel()*4,extra_root_events_joined=True,
            debug_native_checks_preclude_performance_claim=self.verify_native_base)
        return report
