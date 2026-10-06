"""Bound repeated KV to eight query heads for Gemma's global and sliding layouts."""

from types import FunctionType
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.integrations.sdpa_attention import repeat_kv
import gemma_tiled_efficient_training_v3 as prior

NAME = 'gemma_tiled_efficient_training_v4'
QUERY_HEAD_CHUNK = 8
QUERY_CHUNK, TrainingMask, training_mask = prior.QUERY_CHUNK, prior.TrainingMask, prior.training_mask

def _attend(query, key, value, q_start, k_start, window, scaling):
    q_positions = torch.arange(q_start, q_start+query.shape[2], device=query.device)[:, None]
    k_positions = torch.arange(k_start, k_start+key.shape[2], device=query.device)[None, :]
    allowed = k_positions <= q_positions
    if window is not None:
        allowed &= k_positions > q_positions-window
    groups = query.shape[1] // key.shape[1]
    # Bound materialized repeated heads, including the global 32Q/4KV layout.
    kv_chunk = min(prior.KV_HEAD_CHUNK, max(1, QUERY_HEAD_CHUNK // groups))
    pieces = []
    for start in range(0, key.shape[1], kv_chunk):
        end = min(start+kv_chunk, key.shape[1])
        q = query[:, start*groups:end*groups].float()
        k = repeat_kv(key[:, start:end], groups)
        v = repeat_kv(value[:, start:end], groups)
        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v,
                attn_mask=allowed[None, None], dropout_p=0.0, scale=scaling, is_causal=False)
        pieces.append(out.to(query.dtype))
    return torch.cat(pieces, dim=1)


_scope = dict(prior.tiled_attention_forward.__globals__, _attend=_attend)
tiled_attention_forward = FunctionType(prior.tiled_attention_forward.__code__, _scope,
    prior.tiled_attention_forward.__name__, prior.tiled_attention_forward.__defaults__)


def register_training_backend():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    ALL_ATTENTION_FUNCTIONS.register(NAME, tiled_attention_forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register(NAME, training_mask)
    return NAME
