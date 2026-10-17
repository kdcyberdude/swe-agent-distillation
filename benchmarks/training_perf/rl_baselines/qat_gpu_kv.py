"""Native-order KV gradients with one GPU head accumulator at a time."""

QUERY_HEAD_CHUNK = 2


def create(backend, clear_cache, report=lambda *args:None):
    import torch
    from torch.autograd.function import once_differentiable
    import gemma_tiled_efficient_training_v4 as kernel
    parent=backend._ReleasedInputsBackward

    class GPUKVBackward(parent):
        @staticmethod
        def forward(ctx,*args):
            ctx.layer_index=getattr(args[3],'layer_idx',-1)
            return parent.forward(ctx,*args)

        @staticmethod
        @once_differentiable
        def backward(ctx,grad_output):
            clear_cache()
            query,key,value=ctx.saved_tensors
            query_device,key_device,value_device=query.device,key.device,value.device
            grad_query=torch.empty_like(query,device='cpu')
            grad_key=torch.empty_like(key,device='cpu')
            grad_value=torch.empty_like(value,device='cpu')
            report(ctx,query,key,value,'unpacked')
            groups=query.shape[1]//key.shape[1]
            # For each KV element, preserve descending query-tile and Q-head
            # addition order. Only the interleaving of independent KV heads changes.
            for head in reversed(range(key.shape[1])):
                accumulated_key=torch.zeros_like(key[:,head:head+1],dtype=torch.float32)
                accumulated_value=torch.zeros_like(value[:,head:head+1],dtype=torch.float32)
                if head==key.shape[1]-1:
                    report(ctx,query,key,value,'one_GPU_KV_head')
                for start in reversed(range(0,query.shape[2],backend.QUERY_CHUNK)):
                    end=min(start+backend.QUERY_CHUNK,query.shape[2])
                    k_start=0 if ctx.window is None else max(0,start-ctx.window+1)
                    for q_start in reversed(range(head*groups,(head+1)*groups,QUERY_HEAD_CHUNK)):
                        q_stop=min(q_start+QUERY_HEAD_CHUNK,(head+1)*groups)
                        with torch.enable_grad():
                            q=query[:,q_start:q_stop,start:end].detach().requires_grad_()
                            k=key[:,head:head+1,k_start:end].detach().float().requires_grad_()
                            v=value[:,head:head+1,k_start:end].detach().float().requires_grad_()
                            output=kernel._attend(q,k,v,start,k_start,ctx.window,ctx.scaling)
                            gradients=torch.autograd.grad(output,(q,k,v),
                                grad_output[:,start:end,q_start:q_stop].transpose(1,2))
                        grad_query[:,q_start:q_stop,start:end].copy_(gradients[0])
                        accumulated_key[:,:,k_start:end].add_(gradients[1])
                        accumulated_value[:,:,k_start:end].add_(gradients[2])
                        del q,k,v,output,gradients
                grad_key[:,head:head+1].copy_(accumulated_key.to(key.dtype))
                grad_value[:,head:head+1].copy_(accumulated_value.to(value.dtype))
                del accumulated_key,accumulated_value
            del query,key,value
            return (grad_query.to(query_device),grad_key.to(key_device),grad_value.to(value_device),
                None,None,None,None,None,None,None)
    return GPUKVBackward
