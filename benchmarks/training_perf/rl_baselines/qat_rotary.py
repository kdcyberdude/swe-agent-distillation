"""Bound native inference rotary output storage; preserve learner binding."""
from types import FunctionType,MethodType


def buffer(torch,inputs,cos,sin,part,original,unsqueeze_dim=2,reuse_input=False):
    if torch.is_grad_enabled() or inputs.shape[1]<=1024:
        return original(inputs,cos,sin,unsqueeze_dim=unsqueeze_dim)
    output=inputs if reuse_input else torch.empty(inputs.shape,device=inputs.device,dtype=inputs.dtype)
    for start in range(0,inputs.shape[1],1024):
        end=min(start+1024,inputs.shape[1])
        output[:,start:end].copy_(part(inputs[:,start:end],cos[:,start:end],sin[:,start:end],unsqueeze_dim=unsqueeze_dim))
    return output


def install(torch,policy,audit):
    from qat_chunked_activations_policy_v1 import chunked_rotary,apply_rotary_pos_emb
    for layer in policy.text_model.layers:
        module=layer.self_attn
        q_heads=module.q_proj.base_layer.weight.shape[0]//module.head_dim
        kv_heads=module.k_proj.weight.shape[0]//module.head_dim
        if q_heads!=32 or kv_heads not in (16,4):
            raise ValueError('Query reuse requires actual32Q/16localKV/4globalKV projection geometry')
    saved,gates=[],{}
    def routed(inputs,cos,sin,unsqueeze_dim=1):
        reuse_input=inputs.shape[-2]==32
        if not torch.is_grad_enabled() and inputs.shape[1]>1024:
            key=str(tuple(inputs.shape[2:]))
            if key not in gates:
                n=min(2049,inputs.shape[1])
                native=chunked_rotary(inputs[:,:n],cos[:,:n],sin[:,:n],unsqueeze_dim)
                candidate=buffer(torch,inputs[:,:n].clone() if reuse_input else inputs[:,:n],
                    cos[:,:n],sin[:,:n],apply_rotary_pos_emb,chunked_rotary,unsqueeze_dim,reuse_input=reuse_input)
                exact=torch.equal(native,candidate)
                gates[key]=dict(represented_output_exact=exact,tokens=n,inference_only=True,arithmetic_changed=False)
                audit['qat_rotary_buffer_gates']=dict(gates)
                if not exact:raise ValueError('Rotary output buffer changed native represented values')
        return buffer(torch,inputs,cos,sin,apply_rotary_pos_emb,chunked_rotary,unsqueeze_dim,reuse_input=reuse_input)
    for layer in policy.text_model.layers:
        module=layer.self_attn;original=module.forward;function=original.__func__
        if function.__globals__.get('apply_rotary_pos_emb') is not chunked_rotary:
            raise ValueError('Expected original native rotary chunk binding')
        replacement=FunctionType(function.__code__,{**function.__globals__,'apply_rotary_pos_emb':routed},
            function.__name__,function.__defaults__,function.__closure__)
        replacement.__kwdefaults__=function.__kwdefaults__
        saved.append((module,original));module.forward=MethodType(replacement,module)
    def restore():
        for module,original in saved:module.forward=original
    return restore
