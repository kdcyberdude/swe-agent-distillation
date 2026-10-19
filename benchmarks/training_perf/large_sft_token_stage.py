"""Native token layers sharing one projection and attention binding per stage.

Install Q/K/V and gate/up sibling reuse once for the whole policy. Dispatch
cached projection values to their owning layer; nesting whole-policy bindings
for every decoder would incorrectly multiply capture states and launch work.
This module contains no distributed scheduling or model admission.
"""
from contextlib import contextmanager
from types import FunctionType,MethodType,SimpleNamespace

try:
    from . import large_sft_fast_token_layer as fast
except ImportError:
    import large_sft_fast_token_layer as fast


@contextmanager
def binding(torch,policy,native,layers):
    assert layers and len({layer.index for layer in layers})==len(layers)
    by_index={layer.index:layer for layer in layers}
    attention_restores=[];mlp_restores=[]
    pristine={layer.index:layer.module.mlp._original_forward for layer in layers}
    try:
        for layer in layers:
            module=layer.module.self_attn;old=module.forward;original=old.__func__
            interface=SimpleNamespace(get_interface=lambda *_,_layer=layer:_layer.interface)
            function=FunctionType(original.__code__,{**original.__globals__,'ALL_ATTENTION_FUNCTIONS':interface},
                original.__name__,original.__defaults__,original.__closure__)
            function.__kwdefaults__=original.__kwdefaults__
            replacement=MethodType(function,module);module.forward=replacement
            attention_restores.append((module,old,replacement))
        with fast.local.qkv.binding(policy,native,enabled=True),fast.local.mlp.binding(policy,native,enabled=True):
            original_native=native._native_forward
            def projection(inputs,spec):
                layer=by_index[spec['layer']]
                kind=fast.local.KINDS.get(spec['stem'].split('.')[-1])
                if layer.mode=='control' or kind is None:return original_native(inputs,spec)
                if layer.mode=='forward':
                    assert kind not in layer.saved_fields
                    result=original_native(inputs,spec);layer.saved_fields[kind]=result.detach()
                    return result
                assert layer.mode=='replay' and layer.fields is not None
                result=layer.fields[kind].clone(memory_format=torch.contiguous_format)
                layer.projection_reuses[kind]+=1
                return result
            for layer in layers:
                module=layer.module.mlp;old=module.forward
                def forward(_module,inputs,_layer=layer,_old=old):
                    return pristine[_layer.index](_module,inputs) if _layer.mode=='replay' else _old(inputs)
                replacement=MethodType(forward,module);module.forward=replacement
                mlp_restores.append((module,old,replacement))
            native._native_forward=projection
            try:yield
            finally:
                assert native._native_forward is projection
                native._native_forward=original_native
                for module,old,replacement in reversed(mlp_restores):
                    assert module.forward is replacement;module.forward=old
    finally:
        for module,old,replacement in reversed(attention_restores):
            assert module.forward is replacement;module.forward=old


class Stage:
    def __init__(self,torch,policy,indices,native,total,position_embeddings):
        assert indices and sorted(set(indices))==list(indices)
        self.torch,self.policy,self.native=torch,policy,native
        self.layers=[(fast.GlobalLayer if index%6==5 else fast.LocalLayer)(
            torch,policy,index,native,total,position_embeddings[index%6==5]) for index in indices]
        self.rows=[tuple(p for p in layer.module.parameters() if p.requires_grad) for layer in self.layers]

    def binding(self):return binding(self.torch,self.policy,self.native,self.layers)

    def call(self,hidden,start):
        for layer in self.layers:hidden=layer.call(hidden,start)
        return hidden

    def forward(self,hidden,start):
        for layer in self.layers:hidden=layer.forward(hidden,start)
        return hidden

    def begin_backward(self):
        for layer in self.layers:layer.begin_backward()

    def reset(self,total,position_embeddings):
        for layer in self.layers:
            assert layer.values.closed and not layer.saved_fields and layer.fields is None
            layer.total=total;layer.positions=position_embeddings[layer.index%6==5]
            if layer.index%6==5:
                layer.core,layer.frame=fast.global_layer.provider(layer,self.torch,total,layer.values.device)
            else:
                layer.frame=fast.local.attention.Frame(self.torch,total,layer.values.device,
                    layer.frame.forward_operation)
            layer.values.begin(total);layer.mode='control';layer.start=None
            layer.native_checks={kind:0 for kind in fast.local.KINDS.values()}
            layer.projection_reuses={kind:0 for kind in fast.local.KINDS.values()}
            layer.replay_calls=layer.skipped_attention_replays=0

    def backward(self,start,incoming,parameters):
        expected=tuple(p for rows in self.rows for p in rows)
        assert len(parameters)==len(expected) and all(p is q for p,q in zip(parameters,expected))
        gradients=[]
        for layer,rows in reversed(list(zip(self.layers,self.rows))):
            incoming,*values=layer.backward(start,incoming,rows)
            gradients[:0]=values
        return (incoming,*gradients)

    def finish(self):return dict(layers=[dict(index=layer.index,**layer.finish()) for layer in self.layers])
