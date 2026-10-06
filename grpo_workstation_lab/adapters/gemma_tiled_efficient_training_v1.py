"""Unqualified query-tiled efficient attention for unpadded Gemma text training."""

from inspect import getclosurevars
from typing import NamedTuple

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint
from transformers.integrations.sdpa_attention import repeat_kv
from transformers.masking_utils import causal_mask_function, sliding_window_overlay

NAME = "gemma_tiled_efficient_training_v1"
QUERY_CHUNK = 1024


class TrainingMask(NamedTuple):
    length: int
    window: int | None


def training_mask(batch_size, q_length, kv_length, q_offset=0, kv_offset=0,
                  attention_mask=None, local_size=None, use_vmap=False, mask_function=None, **kwargs):
    if (batch_size != 1 or q_length != kv_length or q_offset != 0 or kv_offset != 0
            or attention_mask is not None or use_vmap):
        raise ValueError("This candidate requires one unpadded, unpacked, uncached training sequence")
    if kwargs["config"].use_bidirectional_attention == "all":
        raise ValueError("Bidirectional attention is outside this candidate")
    # The installed mask factory does not set use_vmap for every packed overlay.
    # Accept only its canonical causal/1024-window predicates, never discard an overlay.
    if local_size is None:
        canonical = mask_function is causal_mask_function
    else:
        functions = getclosurevars(mask_function).nonlocals.get("mask_functions", ())
        canonical = (len(functions) == 2 and functions[1] is causal_mask_function
                     and functions[0].__code__ is sliding_window_overlay(local_size).__code__
                     and getclosurevars(functions[0]).nonlocals.get("sliding_window") == local_size)
    if not canonical:
        raise ValueError("Packed or custom mask overlays are outside this candidate")
    return TrainingMask(q_length, local_size)


def _attend(query, key, value, q_start, k_start, window, scaling):
    # Build the original positions' mask, including nonzero chunk offsets.
    q_positions = torch.arange(q_start, q_start + query.shape[2], device=query.device)[:, None]
    k_positions = torch.arange(k_start, k_start + key.shape[2], device=query.device)[None, :]
    allowed = k_positions <= q_positions
    if window is not None:
        allowed = allowed & (k_positions > q_positions - window)
    groups = query.shape[1] // key.shape[1]
    key = repeat_kv(key, groups)
    value = repeat_kv(value, groups)
    with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
        return torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=allowed[None, None], dropout_p=0.0,
            scale=scaling, is_causal=False)


def tiled_attention_forward(module, query, key, value, attention_mask,
                            dropout=0.0, scaling=None, is_causal=None,
                            position_bias=None, **kwargs):
    if (dropout != 0 or position_bias is not None or kwargs.get("output_attentions", False)
            or is_causal is False or not module.is_causal):
        raise ValueError("This candidate requires zero-dropout causal text attention")
    window = module.sliding_window
    if (not isinstance(attention_mask, TrainingMask) or attention_mask.window != window
            or query.shape[0] != 1 or query.shape[2] != attention_mask.length
            or key.shape[2] != attention_mask.length or key.shape != value.shape
            or query.shape[1] != key.shape[1] * module.num_key_value_groups):
        raise ValueError("Training mask or Gemma Q/K/V geometry differs")
    pieces = []
    for start in range(0, query.shape[2], QUERY_CHUNK):
        end = min(start + QUERY_CHUNK, query.shape[2])
        k_start = 0 if window is None else max(0, start - window + 1)
        args = (query[:, :, start:end], key[:, :, k_start:end], value[:, :, k_start:end],
                start, k_start, window, scaling)
        # Recompute each tile's repeated KV/mask/kernel instead of saving all tiles' biases.
        out = checkpoint(_attend, *args, use_reentrant=False, preserve_rng_state=False)
        pieces.append(out.transpose(1, 2))
    # Concatenate directly in Gemma's output layout, avoiding another full output copy.
    return torch.cat(pieces, dim=1), None


def register_training_backend():
    """Explicit opt-in registration; importing this module changes no backend."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

    ALL_ATTENTION_FUNCTIONS.register(NAME, tiled_attention_forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register(NAME, training_mask)
    return NAME
