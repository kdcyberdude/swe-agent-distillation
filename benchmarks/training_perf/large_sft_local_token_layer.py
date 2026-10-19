"""One native Gemma local layer with token-range attention and cached replay.

Keep the factory's layer/attention formulas, LoRA, normalization and original
OwnerFixedBase backward. Recompute current Q/K/V; inject current and future
local attention gradients through the two-block attention frame. Retained
O/gate/up/down replace only their original frozen projection forward values.
Operation experiment only, before a distributed pipeline or model pilot.
"""
from contextlib import contextmanager
import inspect
from types import FunctionType,MethodType,SimpleNamespace

try:
    from . import large_sft_local_token_stream as attention
    from . import large_sft_qkv_reuse as qkv
    from . import large_sft_projection_reuse as mlp
    from . import large_sft_token_values as values
except ImportError:
    import large_sft_local_token_stream as attention
    import large_sft_qkv_reuse as qkv
    import large_sft_projection_reuse as mlp
    import large_sft_token_values as values

KINDS={'o_proj':'O','gate_proj':'gate','up_proj':'up','down_proj':'down'}


class Layer:
    def __init__(self,torch,policy,index,native,total,position_embeddings):
        self.torch,self.policy,self.index,self.native=torch,policy,index,native
        self.module=policy.text_model.layers[index]
        assert index%6!=5 and self.module.self_attn.sliding_window==1024
        self.total,self.positions=total,position_embeddings
        self.core=attention.current.create(torch,enabled=True)
        original=inspect.getclosurevars(self.core.forward).nonlocals['compute']
        namespace=dict(original.__globals__)
        exec(compile(attention.forward_source(),__file__+':native_forward_range','exec'),namespace)
        device=torch.device('cuda',torch.cuda.current_device())
        self.frame=attention.Frame(torch,total,device,namespace['_compute'])
        self.stream=torch.cuda.Stream(device=device)
        self.values=values.Cache(torch,device,self.stream)
        self.values.begin(total)
        self.mode='control';self.start=None;self.fields=None
        self.native_checks={kind:0 for kind in KINDS.values()}
        self.saved_fields={};self.replay_calls=0
        layer=self
        class Control(torch.autograd.Function):
            @staticmethod
            def forward(ctx,q,k,v):
                ctx.save_for_backward(q,k,v)
                return layer.core.forward(q,k,v,1024)
            @staticmethod
            def backward(ctx,incoming):return layer.core.vjp(*ctx.saved_tensors,incoming,1024)
        class Stream(torch.autograd.Function):
            @staticmethod
            def forward(ctx,q,k,v):
                if layer.mode=='forward':return layer.frame.forward(q,k,v,layer.start)
                assert layer.mode=='replay'
                ctx.save_for_backward(q);ctx.start=layer.start
                # Warm operation check computes the real attention/O values too.
                return layer.frame.forward_operation(torch,q,layer.frame.k,layer.frame.v,1024,
                    _start=layer.start,_end=layer.start+q.shape[2])
            @staticmethod
            def backward(ctx,incoming):return layer.frame.backward(ctx.saved_tensors[0],incoming,ctx.start)
        self.control,self.stream_attention=Control.apply,Stream.apply

    def interface(self,module,q,k,v,mask,dropout=0.,scaling=1.,**kwargs):
        assert module is self.module.self_attn and float(dropout)==0 and float(scaling)==1.
        assert mask is None and module.sliding_window==1024
        return (self.control if self.mode=='control' else self.stream_attention)(q,k,v),None

    @contextmanager
    def binding(self):
        module=self.module.self_attn;old_attention=module.forward
        original=old_attention.__func__
        interface=SimpleNamespace(get_interface=lambda *_:self.interface)
        function=FunctionType(original.__code__,{**original.__globals__,'ALL_ATTENTION_FUNCTIONS':interface},
            original.__name__,original.__defaults__,original.__closure__)
        function.__kwdefaults__=original.__kwdefaults__
        replacement=MethodType(function,module);module.forward=replacement
        pristine_mlp=self.module.mlp._original_forward
        try:
            with qkv.binding(self.policy,self.native,enabled=True),mlp.binding(self.policy,self.native,enabled=True):
                original_native=self.native._native_forward
                def projection(inputs,spec):
                    kind=KINDS.get(spec['stem'].split('.')[-1])
                    if self.mode=='control' or kind is None:return original_native(inputs,spec)
                    assert spec['layer']==self.index
                    if self.mode=='forward':
                        assert kind not in self.saved_fields
                        result=original_native(inputs,spec)
                        self.saved_fields[kind]=result.detach()
                        return result
                    assert self.mode=='replay' and self.fields is not None
                    result=self.fields[kind].clone(memory_format=self.torch.contiguous_format)
                    expected=original_native(inputs,spec)
                    assert self.torch.equal(result.view(self.torch.int16),expected.view(self.torch.int16)),(self.start,kind,'Cached native projection differs')
                    self.native_checks[kind]+=1
                    return result
                old_mlp=self.module.mlp.forward
                def forward(_module,inputs):
                    # Original expression without a sibling generation or inner
                    # checkpoint when its native outputs are already retained.
                    return pristine_mlp(_module,inputs) if self.mode=='replay' else old_mlp(inputs)
                new_mlp=MethodType(forward,self.module.mlp)
                self.native._native_forward=projection;self.module.mlp.forward=new_mlp
                try:yield self
                finally:
                    assert self.native._native_forward is projection and self.module.mlp.forward is new_mlp
                    self.native._native_forward=original_native;self.module.mlp.forward=old_mlp
        finally:
            assert module.forward is replacement
            module.forward=old_attention

    def call(self,hidden,start):
        end=start+hidden.shape[1]
        return self.module(hidden,position_embeddings=tuple(value[:,start:end] for value in self.positions),
            shared_kv_states={},attention_mask=None)

    def forward(self,hidden,start):
        assert not self.torch.is_grad_enabled() and not self.saved_fields
        self.mode='forward';self.start=start
        self.saved_fields={'root':hidden}
        result=self.call(hidden,start)
        assert set(self.saved_fields)=={name for name,_ in values.FIELDS}
        self.values.put(start,self.saved_fields)
        self.saved_fields={}
        return result

    def begin_backward(self):self.frame.begin_backward()

    def backward(self,start,incoming,parameters):
        self.mode='replay';self.start=start
        self.values.prefetch(start);self.fields=self.values.take(start)
        with self.torch.enable_grad():
            hidden=self.fields['root'].detach().requires_grad_()
            result=self.call(hidden,start)
            gradients=self.torch.autograd.grad(result,(hidden,*parameters),incoming)
        self.fields=None;self.replay_calls+=1
        return gradients

    def finish(self):
        self.values.finish();self.frame.ring.cursor.finish()
        assert self.replay_calls==32 and all(n==32 for n in self.native_checks.values())
        return dict(native_projection_checks=self.native_checks,replay_calls=self.replay_calls,
            attention_calls=self.frame.ring.cursor.calls,value_cache=self.values.report())
