"""Unqualified token-chunked q/v LoRA and q normalization for tiled training."""

import torch
from torch import nn

from qat_tiled_policy_v1 import make_tiled_policy

TOKEN_CHUNK = 1024


class ChunkedLoRA(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.base_layer = original.base_layer
        self.lora_A = original.lora_A
        self.lora_B = original.lora_B
        self.scaling = original.scaling
        self._original_forward = type(original).forward

    def forward(self, inputs):
        pieces = [self._original_forward(self, part)
                  for part in inputs.split(TOKEN_CHUNK, dim=-2)]
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=-2)


class ChunkedQNorm(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.weight = original.weight
        self.eps = original.eps
        self.with_scale = original.with_scale
        self._original_forward = type(original).forward
        self._original_norm = type(original)._norm

    def _norm(self, inputs):
        return self._original_norm(self, inputs)

    def forward(self, inputs):
        # Installed Gemma q_norm receives [batch, sequence, heads, head_dim].
        pieces = [self._original_forward(self, part)
                  for part in inputs.split(TOKEN_CHUNK, dim=1)]
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)


def chunk_policy_qv(policy):
    for layer in policy.text_model.layers:
        attention = layer.self_attn
        for name in ("q_proj", "v_proj"):
            projection = getattr(attention, name)
            if projection is not None:
                setattr(attention, name, ChunkedLoRA(projection))
        attention.q_norm = ChunkedQNorm(attention.q_norm)
    return policy


def make_chunked_qv_policy(base):
    return chunk_policy_qv(make_tiled_policy(base))
