"""Original attention8 forward with a geometry-derived singleton backward tile.

This isolated first-order prototype is not registered as a training backend.
The copied backward differs at its single attend call; CPU accumulation and casts
remain the original. No final returned gradient is patched.
"""
import torch
from torch.autograd.function import once_differentiable
from transformers.integrations.sdpa_attention import repeat_kv
import gemma_tiled_efficient_training_v8 as native
import gemma_tiled_efficient_training_v4 as kernel

QUERY_CHUNK = native.QUERY_CHUNK
BACKWARD_QUERY_HEAD_CHUNK = native.BACKWARD_QUERY_HEAD_CHUNK
_return_gradients = native._return_gradients
original_attend = kernel._attend
OBSERVATIONS = []


def singleton_attend(query, key, value, q_start, k_start, window, scaling):
    OBSERVATIONS.append({'query_shape': list(query.shape), 'key_shape': list(key.shape),
        'q_start': q_start, 'k_start': k_start, 'window': window, 'scaling': scaling,
        'singleton': window is None and q_start == 0 and k_start == 0 and query.shape[2] >= 2})
    if window is not None or q_start != 0 or k_start != 0 or query.shape[2] < 2:
        return original_attend(query, key, value, q_start, k_start, window, scaling)
    assert query.shape[1] % key.shape[1] == 0 and key.shape == value.shape
    groups = query.shape[1] // key.shape[1]
    # The original absolute causal predicate permits only key0 at query0.
    # Autograd of V0 supplies its value contribution and zero Q/K contribution.
    prefix = repeat_kv(value[:, :, :1], groups).to(query.dtype)
    suffix = original_attend(query[:, :, 1:], key, value,
        q_start + 1, k_start, window, scaling)
    return torch.cat((prefix, suffix), dim=2)


class SingletonBackward(native._ReleasedInputsBackward):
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
                for q_start in reversed(range(q_begin, q_end, BACKWARD_QUERY_HEAD_CHUNK)):
                    q_stop = min(q_start + BACKWARD_QUERY_HEAD_CHUNK, q_end)
                    with torch.enable_grad():
                        q = query[:, q_start:q_stop, start:end].detach().requires_grad_()
                        k = key[:, head:head_end, k_start:end].detach().float().requires_grad_()
                        v = value[:, head:head_end, k_start:end].detach().float().requires_grad_()
                        output = singleton_attend(q, k, v, start, k_start, ctx.window, ctx.scaling)
                        gradients = torch.autograd.grad(output, (q, k, v),
                            grad_output[:, start:end, q_start:q_stop].transpose(1, 2))
                    grad_query[:, q_start:q_stop, start:end].copy_(gradients[0])
                    grad_key[:, head:head_end, k_start:end].add_(gradients[1].cpu())
                    grad_value[:, head:head_end, k_start:end].add_(gradients[2].cpu())
                    del q, k, v, output, gradients
        del query, key, value
        gradients = _return_gradients(grad_query, grad_key, grad_value, query_device,
            key_device, value_device, key_dtype, value_dtype)
        return (*gradients, None, None, None, None, None, None, None)
