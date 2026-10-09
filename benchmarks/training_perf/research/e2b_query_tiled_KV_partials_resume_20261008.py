"""Passive expanded-FP32 KV gradient observation; never replace a tensor or gradient."""
from contextlib import contextmanager
from types import SimpleNamespace


def require(ok,message):
    if not ok:raise ValueError(message)


@contextmanager
def observe(tokens,dim):
    import torch
    from transformers.models.gemma4 import modeling_gemma4 as module
    original=module.repeat_kv;handles=[]
    result=SimpleNamespace(partials={},calls=[],callbacks=[],original_repeat_kv_restored=False)
    def repeat(operand,groups):
        index=len(result.calls);require(index<2 and groups==8,'Exactly original K then V expansion required')
        name=('gK32','gV32')[index]
        require(operand.dtype==torch.float32 and tuple(operand.shape)==(1,1,tokens,dim) and operand.requires_grad,
                'Actual represented FP32 shared KV cast required')
        output=original(operand,groups)
        require(output.dtype==torch.float32 and tuple(output.shape)==(1,8,tokens,dim) and output.requires_grad,
                'Original FP32 expanded GQA8 operand required')
        result.calls.append({'name':name,'input_shape':list(operand.shape),'input_stride':list(operand.stride()),
            'expanded_shape':list(output.shape),'expanded_stride':list(output.stride()),'dtype':'F32','original_tensor_returned':True})
        def hook(key,shape,before_shared):
            def capture(incoming):
                require(key not in result.partials and incoming.dtype==torch.float32 and tuple(incoming.shape)==shape,
                        'One original FP32 incoming expanded/shared gradient required')
                result.partials[key]=incoming.detach().contiguous().cpu().clone()
                result.callbacks.append({'name':key,'shape':list(incoming.shape),'stride':list(incoming.stride()),
                    'dtype':'F32','callback_returned_None':True,'captured_before_repeat_kv_shared_head_reduction':before_shared,
                    'captured_after_repeat_kv_shared_head_reduction':not before_shared})
                return None
            return capture
        handles.append(output.register_hook(hook('expanded_'+name,(1,8,tokens,dim),True)))
        handles.append(operand.register_hook(hook('shared_'+name,(1,1,tokens,dim),False)))
        return output
    module.repeat_kv=repeat
    try:
        yield result
        require(len(result.calls)==2 and len(result.callbacks)==4
                and set(result.partials)=={'expanded_gK32','expanded_gV32','shared_gK32','shared_gV32'},
                'Complete expanded KV observations required')
    finally:
        for handle in handles:handle.remove()
        module.repeat_kv=original
        result.original_repeat_kv_restored=module.repeat_kv is original
        require(result.original_repeat_kv_restored,'Original repeat_kv restoration failed')
