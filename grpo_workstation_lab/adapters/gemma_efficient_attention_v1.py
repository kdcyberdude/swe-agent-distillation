"""Unqualified Gemma SDPA candidate; force efficient dispatch without GQA fallback."""

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.integrations.sdpa_attention import repeat_kv


def efficient_attention_forward(module, query, key, value, attention_mask,
                                dropout=0.0, scaling=None, is_causal=None,
                                position_bias=None, **kwargs):
    if position_bias is not None or kwargs.get("output_attentions", False):
        raise ValueError("This Gemma candidate has no position bias or attention-weight output")
    if dropout != 0:
        raise ValueError("This candidate qualifies only Gemma's zero-dropout path")
    groups = module.num_key_value_groups
    if (query.shape[1] != key.shape[1] * groups or
            key.shape[1] != value.shape[1]):
        raise ValueError("Gemma query/KV head contract differs")
    key = repeat_kv(key, groups)
    value = repeat_kv(value, groups)
    q_length, kv_length = query.shape[2], key.shape[2]
    causal = getattr(module, "is_causal", True) if is_causal is None else is_causal
    window = getattr(module, "sliding_window", None)
    if window is not None and kv_length > window and attention_mask is None:
        raise ValueError("Long sliding attention requires the original explicit mask")
    causal = q_length > 1 and attention_mask is None and causal
    # Match the installed Transformers prefill/static-cache slicing semantics.
    if causal and kv_length > q_length:
        key, value = key[:, :, :q_length, :], value[:, :, :q_length, :]
    with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
        output = torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, dropout_p=0.0,
            scale=scaling, is_causal=causal)
    return output.transpose(1, 2).contiguous(), None
