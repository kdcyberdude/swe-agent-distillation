"""Attention8 forward with bounded, per-KV-block device accumulation.

Candidate only: CUDA gradient agreement, memory, and throughput remain unqualified.
Keep each KV block's original FP32 addition order; flush its gradients once.
"""
import torch
from torch.autograd.function import once_differentiable
import gemma_tiled_efficient_training_v8 as previous

NAME = 'gemma_kv_accumulator_attention_v1'
TrainingMask, training_mask = previous.TrainingMask, previous.training_mask
QUERY_CHUNK = previous.QUERY_CHUNK
BACKWARD_QUERY_HEAD_CHUNK = previous.BACKWARD_QUERY_HEAD_CHUNK
MAX_ACCUMULATOR_BYTES = 128 * 1024**2
GPU_RESERVE_BYTES = 512 * 1024**2
_LAST_BACKWARD = {}


def accumulator_bytes(query, key, value):
    groups = query.shape[1] // key.shape[1]
    heads = min(key.shape[1], max(1, BACKWARD_QUERY_HEAD_CHUNK // groups))
    return key.shape[0] * heads * key.shape[2] * (key.shape[3] + value.shape[3]) * 4


def can_accumulate(device, needed):
    if needed > MAX_ACCUMULATOR_BYTES:
        return False
    return device.type == 'cpu' or torch.cuda.mem_get_info(device)[0] >= needed + GPU_RESERVE_BYTES


def backward_readout():
    return dict(_LAST_BACKWARD)


def _accumulate_by_kv_head(query, key, value, grad_output, window, scaling):
    grad_query = torch.empty_like(query, device='cpu')
    grad_key = torch.empty_like(key, dtype=torch.float32, device='cpu')
    grad_value = torch.empty_like(value, dtype=torch.float32, device='cpu')
    groups = query.shape[1] // key.shape[1]
    kv_chunk = max(1, BACKWARD_QUERY_HEAD_CHUNK // groups)
    flush_bytes = flushes = 0
    for head in reversed(range(0, key.shape[1], kv_chunk)):
        head_end = min(head + kv_chunk, key.shape[1])
        dk = torch.zeros_like(key[:, head:head_end], dtype=torch.float32)
        dv = torch.zeros_like(value[:, head:head_end], dtype=torch.float32)
        q_begin, q_end = head * groups, head_end * groups
        # Only independent KV blocks move outside the query loop. For each
        # element, query-tile and query-head contribution order stays unchanged.
        for start in reversed(range(0, query.shape[2], QUERY_CHUNK)):
            end = min(start + QUERY_CHUNK, query.shape[2])
            k_start = 0 if window is None else max(0, start - window + 1)
            for q_start in reversed(range(q_begin, q_end, BACKWARD_QUERY_HEAD_CHUNK)):
                q_stop = min(q_start + BACKWARD_QUERY_HEAD_CHUNK, q_end)
                with torch.enable_grad():
                    q = query[:, q_start:q_stop, start:end].detach().requires_grad_()
                    k = key[:, head:head_end, k_start:end].detach().float().requires_grad_()
                    v = value[:, head:head_end, k_start:end].detach().float().requires_grad_()
                    output = previous.kernel._attend(q, k, v, start, k_start, window, scaling)
                    gradients = torch.autograd.grad(output, (q, k, v),
                        grad_output[:, start:end, q_start:q_stop].transpose(1, 2))
                grad_query[:, q_start:q_stop, start:end].copy_(gradients[0])
                dk[:, :, k_start:end].add_(gradients[1])
                dv[:, :, k_start:end].add_(gradients[2])
                del q, k, v, output, gradients
        grad_key[:, head:head_end].copy_(dk)
        grad_value[:, head:head_end].copy_(dv)
        flush_bytes += (dk.numel() + dv.numel()) * 4
        flushes += 2
        del dk, dv  # Release before staging the next KV block or returned grads.
    _LAST_BACKWARD.update(mode='kv_block_accumulation', device=str(query.device),
        accumulator_bytes=accumulator_bytes(query, key, value),
        kv_flush_bytes=flush_bytes, kv_flushes=flushes)
    return grad_query, grad_key, grad_value


class _KVAccumulatedBackward(previous._ReleasedInputsBackward):
    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        query, key, value = ctx.saved_tensors
        needed = accumulator_bytes(query, key, value)
        if not can_accumulate(query.device, needed):
            _LAST_BACKWARD.clear()
            _LAST_BACKWARD.update(mode='attention8_fallback', accumulator_bytes=needed)
            # Do not keep an extra save_on_cpu unpack beside the fallback's inputs.
            del query, key, value
            return previous._ReleasedInputsBackward.backward(ctx, grad_output)
        devices = query.device, key.device, value.device
        dtypes = key.dtype, value.dtype
        gradients = _accumulate_by_kv_head(query, key, value, grad_output, ctx.window, ctx.scaling)
        del query, key, value
        return (*previous._return_gradients(*gradients, *devices, *dtypes),
            None, None, None, None, None, None, None)


def tiled_attention_forward(module, query, key, value, attention_mask, dropout=0.0,
                            scaling=None, is_causal=None, position_bias=None, **kwargs):
    return _KVAccumulatedBackward.apply(query, key, value, module, attention_mask,
        dropout, scaling, is_causal, position_bias, kwargs), None


def register_training_backend():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    ALL_ATTENTION_FUNCTIONS.register(NAME, tiled_attention_forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register(NAME, training_mask)
    return NAME
