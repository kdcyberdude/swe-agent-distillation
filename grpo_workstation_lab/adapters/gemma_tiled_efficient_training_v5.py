"""Recompute one query/head block and accumulate KV gradients without full-view scatters."""

import torch
from torch.autograd.function import once_differentiable
import gemma_tiled_efficient_training_v4 as prior

NAME = 'gemma_tiled_efficient_training_v5'
TrainingMask, training_mask = prior.TrainingMask, prior.training_mask
QUERY_CHUNK = prior.QUERY_CHUNK


class _GroupedBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, module, mask, dropout, scaling, is_causal, position_bias, kwargs):
        # Reuse the original validation, masks, FP32 kernel and BF16 outputs.
        result, _ = prior.tiled_attention_forward(module,query,key,value,mask,
            dropout=dropout,scaling=scaling,is_causal=is_causal,position_bias=position_bias,**kwargs)
        ctx.save_for_backward(query,key,value)
        ctx.window, ctx.scaling = module.sliding_window, scaling
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        query,key,value = ctx.saved_tensors
        grad_query = torch.empty_like(query)
        grad_key = torch.zeros_like(key,dtype=torch.float32)
        grad_value = torch.zeros_like(value,dtype=torch.float32)
        groups = query.shape[1]//key.shape[1]
        kv_chunk = min(prior.prior.KV_HEAD_CHUNK,max(1,prior.QUERY_HEAD_CHUNK//groups))
        # Reverse query blocks matches the previous graph's accumulation order.
        for start in reversed(range(0,query.shape[2],QUERY_CHUNK)):
            end = min(start+QUERY_CHUNK,query.shape[2])
            k_start = 0 if ctx.window is None else max(0,start-ctx.window+1)
            for head in reversed(range(0,key.shape[1],kv_chunk)):
                head_end = min(head+kv_chunk,key.shape[1])
                q_begin,q_end = head*groups,head_end*groups
                # These are leaves: their backward creates block-sized gradients,
                # rather than a whole32768-Q scatter for every query block.
                with torch.enable_grad():
                    q = query[:,q_begin:q_end,start:end].detach().requires_grad_()
                    k = key[:,head:head_end,k_start:end].detach().float().requires_grad_()
                    v = value[:,head:head_end,k_start:end].detach().float().requires_grad_()
                    output = prior._attend(q,k,v,start,k_start,ctx.window,ctx.scaling)
                    gradients = torch.autograd.grad(output,(q,k,v),
                        grad_output[:,start:end,q_begin:q_end].transpose(1,2))
                grad_query[:,q_begin:q_end,start:end].copy_(gradients[0])
                grad_key[:,head:head_end,k_start:end].add_(gradients[1])
                grad_value[:,head:head_end,k_start:end].add_(gradients[2])
                del q,k,v,output,gradients
        return grad_query,grad_key.to(key.dtype),grad_value.to(value.dtype),None,None,None,None,None,None,None


def tiled_attention_forward(module,query,key,value,attention_mask,dropout=0.0,
                            scaling=None,is_causal=None,position_bias=None,**kwargs):
    result = _GroupedBackward.apply(query,key,value,module,attention_mask,
        dropout,scaling,is_causal,position_bias,kwargs)
    return result,None


def register_training_backend():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    ALL_ATTENTION_FUNCTIONS.register(NAME,tiled_attention_forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register(NAME,training_mask)
    return NAME
