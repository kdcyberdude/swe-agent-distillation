"""Unqualified FP32 attention work on BF16 inputs/outputs; fixed 1024 query tiles."""

from types import FunctionType

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint
from transformers.integrations.sdpa_attention import repeat_kv

import gemma_tiled_efficient_training_v1 as prior

NAME = "gemma_tiled_efficient_training_v2"
QUERY_CHUNK, TrainingMask, training_mask = prior.QUERY_CHUNK, prior.TrainingMask, prior.training_mask


def _attend(query, key, value, q_start, k_start, window, scaling):
    q_positions = torch.arange(q_start, q_start + query.shape[2], device=query.device)[:, None]
    k_positions = torch.arange(k_start, k_start + key.shape[2], device=query.device)[None, :]
    allowed = k_positions <= q_positions
    if window is not None:
        allowed &= k_positions > q_positions - window
    groups = query.shape[1] // key.shape[1]
    key, value = repeat_kv(key, groups), repeat_kv(value, groups)
    with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
        output = torch.nn.functional.scaled_dot_product_attention(query.float(), key, value,
            attn_mask=allowed[None, None], dropout_p=0.0, scale=scaling, is_causal=False)
    return output.to(query.dtype)


def tiled_attention_forward(module, query, key, value, attention_mask, dropout=0.0,
                            scaling=None, is_causal=None, position_bias=None, **kwargs):
    if query.dtype not in (torch.float32, torch.bfloat16) or key.dtype != query.dtype or value.dtype != query.dtype:
        raise ValueError("This candidate requires matching FP32 or BF16 Q/K/V")
    # Convert unrepeated KV once, so gradients from query tiles/grouped heads
    # accumulate in FP32 before returning to the original input dtype.
    scope = dict(prior.__dict__, _attend=_attend)
    forward = FunctionType(prior.tiled_attention_forward.__code__, scope,
        prior.tiled_attention_forward.__name__, prior.tiled_attention_forward.__defaults__)
    return forward(module, query, key.float(), value.float(), attention_mask,
        dropout, scaling, is_causal, position_bias, **kwargs)


def register_training_backend():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

    ALL_ATTENTION_FUNCTIONS.register(NAME, tiled_attention_forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register(NAME, training_mask)
    return NAME
