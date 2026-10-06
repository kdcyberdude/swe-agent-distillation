"""Bound FP32 Q/K normalization plus RoPE, rounding once at BF16 output."""

from __future__ import annotations

from types import MethodType
import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4TextAttention, ALL_ATTENTION_FUNCTIONS, eager_attention_forward, rotate_half)
from qat_chunked_activations_policy_v1 import chunked_rotary

TOKEN_CHUNK = 1024


def one_chunk(inputs, weight, cos, sin, eps):
    normalized = inputs.float() * torch.rsqrt(inputs.float().square().mean(-1, keepdim=True) + eps)
    normalized = normalized * weight.float()
    rotated = normalized * cos.unsqueeze(2).float() + rotate_half(normalized) * sin.unsqueeze(2).float()
    return rotated.to(inputs.dtype)


def fused_qk_norm_rope(inputs, norm, cos, sin):
    if (inputs.ndim != 4 or inputs.shape[-1] not in (256, 512)
            or inputs.dtype != torch.bfloat16 or not norm.with_scale
            or cos.shape != sin.shape or cos.shape != inputs.shape[:2] + inputs.shape[-1:]):
        raise ValueError('Exact BF16 Gemma4 Q/K and expanded proportional/default cos/sin required')
    pieces = []
    for start in range(0, inputs.shape[1], TOKEN_CHUNK):
        part, c, s = inputs[:, start:start+TOKEN_CHUNK], cos[:, start:start+TOKEN_CHUNK], sin[:, start:start+TOKEN_CHUNK]
        if torch.is_grad_enabled() and part.requires_grad:
            value = checkpoint(one_chunk, part, norm.weight, c, s, norm.eps,
                use_reentrant=False, preserve_rng_state=False)
        else:
            value = one_chunk(part, norm.weight, c, s, norm.eps)
        pieces.append(value)
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)


def fused_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: torch.Tensor,
    attention_mask: torch.Tensor | None,
    shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]],
    past_key_values: Cache | None = None,
    **kwargs: Unpack[FlashAttentionKwargs],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    cos, sin = position_embeddings

    query_states = self.q_proj(hidden_states).view(hidden_shape)
    query_states = fused_qk_norm_rope(query_states, self.q_norm, cos, sin)
    query_states = query_states.transpose(1, 2)

    # For layers with shared KV (from kv sharing point onwards), we reuse the same keys/values states as the last non-sharing layer.
    # We cannot simply reuse the cached state if we have a Cache, as sliding layers will not remember the full states in their Cache
    # once we are past the sliding window - so we always use `shared_kv_states` instead, even when past_key_values is not None
    if self.is_kv_shared_layer:
        key_states, value_states = shared_kv_states[self.layer_type]
        # Device of past layer may be different from current one
        key_states = key_states.to(query_states.device)
        value_states = value_states.to(query_states.device)
    else:
        key_states = self.k_proj(hidden_states).view(hidden_shape)
        value_states = self.v_proj(hidden_states).view(hidden_shape) if self.v_proj is not None else key_states

        key_states = fused_qk_norm_rope(key_states, self.k_norm, cos, sin)
        key_states = key_states.transpose(1, 2)

        value_states = self.v_norm(value_states)
        value_states = value_states.transpose(1, 2)

    if past_key_values is not None and not self.is_kv_shared_layer:
        key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)
    if self.store_full_length_kv:
        shared_kv_states[self.layer_type] = key_states, value_states

    attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, eager_attention_forward
    )

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def select_actor_aligned_qk_rope(policy):
    if policy.config.num_kv_shared_layers != 0:
        raise ValueError('Actual checkpoint has no shared KV layers')
    for layer in policy.text_model.layers:
        attention = layer.self_attn
        forward = attention.forward.__func__
        original = Gemma4TextAttention.forward
        if (type(attention) is not Gemma4TextAttention
                or forward.__code__ is not original.__code__
                or forward.__globals__.get('apply_rotary_pos_emb') is not chunked_rotary
                or any(forward.__globals__.get(name) is not original.__globals__.get(name)
                       for name in original.__code__.co_names if name != 'apply_rotary_pos_emb')
                or attention.head_dim not in (256, 512)
                or not attention.q_norm.with_scale or not attention.k_norm.with_scale):
            raise ValueError('Unchanged actual Gemma4 attention/norm objects required')
    for layer in policy.text_model.layers:
        layer.self_attn.forward = MethodType(fused_attention_forward, layer.self_attn)
    return policy
