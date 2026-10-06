"""Release unpacked attention inputs before returning CPU-accumulated gradients.

Forward and four-head accumulation are unchanged attention7. Capacity candidate only;
this does not qualify actor parity or an optimizer update.
"""
import torch
from torch.autograd.function import once_differentiable
import gemma_tiled_efficient_training_v7 as previous
import gemma_tiled_efficient_training_v4 as kernel

NAME = 'gemma_tiled_efficient_training_v8'
TrainingMask, training_mask = previous.TrainingMask, previous.training_mask
QUERY_CHUNK = previous.QUERY_CHUNK
BACKWARD_QUERY_HEAD_CHUNK = 4


def _return_gradients(grad_query, grad_key, grad_value, query_device, key_device, value_device, key_dtype, value_dtype):
    # Keep the final FP32-to-BF16 casts on CPU. A combined device/dtype copy
    # may allocate a full FP32 CUDA temporary before producing BF16 output.
    grad_key = grad_key.to(dtype=key_dtype)
    grad_value = grad_value.to(dtype=value_dtype)
    return grad_query.to(query_device), grad_key.to(key_device), grad_value.to(value_device)


class _ReleasedInputsBackward(previous._CPUAccumulatedBackward):
    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        query, key, value = ctx.saved_tensors
        query_device, key_device, value_device = query.device, key.device, value.device
        key_dtype, value_dtype = key.dtype, value.dtype
        grad_query = torch.empty_like(query, device='cpu')
        grad_key = torch.zeros_like(key, dtype=torch.float32, device='cpu')
        grad_value = torch.zeros_like(value, dtype=torch.float32, device='cpu')
        groups = query.shape[1] // key.shape[1]
        kv_chunk = max(1, BACKWARD_QUERY_HEAD_CHUNK // groups)
        for start in reversed(range(0, query.shape[2], QUERY_CHUNK)):
            end = min(start + QUERY_CHUNK, query.shape[2])
            k_start = 0 if ctx.window is None else max(0, start - ctx.window + 1)
            for head in reversed(range(0, key.shape[1], kv_chunk)):
                head_end = min(head + kv_chunk, key.shape[1])
                q_begin, q_end = head * groups, head_end * groups
                # One KV head may serve more than four query heads. Split its
                # queries while accumulating every contribution to the same KV.
                for q_start in reversed(range(q_begin, q_end, BACKWARD_QUERY_HEAD_CHUNK)):
                    q_stop = min(q_start + BACKWARD_QUERY_HEAD_CHUNK, q_end)
                    with torch.enable_grad():
                        q = query[:, q_start:q_stop, start:end].detach().requires_grad_()
                        k = key[:, head:head_end, k_start:end].detach().float().requires_grad_()
                        v = value[:, head:head_end, k_start:end].detach().float().requires_grad_()
                        output = kernel._attend(q, k, v, start, k_start, ctx.window, ctx.scaling)
                        gradients = torch.autograd.grad(output, (q, k, v),
                            grad_output[:, start:end, q_start:q_stop].transpose(1, 2))
                    grad_query[:, q_start:q_stop, start:end].copy_(gradients[0])
                    grad_key[:, head:head_end, k_start:end].add_(gradients[1].cpu())
                    grad_value[:, head:head_end, k_start:end].add_(gradients[2].cpu())
                    del q, k, v, output, gradients
        # save_on_cpu unpacking creates fresh CUDA inputs; the accumulation
        # loop has finished, so release them before allocating returned grads.
        del query, key, value
        gradients = _return_gradients(grad_query, grad_key, grad_value, query_device,
            key_device, value_device, key_dtype, value_dtype)
        return (*gradients, None, None, None, None, None, None, None)


def tiled_attention_forward(module, query, key, value, attention_mask, dropout=0.0,
                            scaling=None, is_causal=None, position_bias=None, **kwargs):
    return _ReleasedInputsBackward.apply(query, key, value, module, attention_mask,
        dropout, scaling, is_causal, position_bias, kwargs), None


def register_training_backend():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    ALL_ATTENTION_FUNCTIONS.register(NAME, tiled_attention_forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register(NAME, training_mask)
    return NAME
