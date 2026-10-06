"""Unqualified MLP/RoPE chunks extending the frozen tiled q/v CPU candidate."""

from types import FunctionType, MethodType

import torch
from torch import nn
from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

from qat_chunked_qv_policy_v1 import chunk_policy_qv
from qat_tiled_policy_v1 import make_tiled_policy

TOKEN_CHUNK = 1024


class ChunkedMLP(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.config = original.config
        self.hidden_size = original.hidden_size
        self.intermediate_size = original.intermediate_size
        self.gate_proj = original.gate_proj
        self.up_proj = original.up_proj
        self.down_proj = original.down_proj
        self.act_fn = original.act_fn
        self._original_forward = type(original).forward

    def forward(self, inputs):
        pieces = [self._original_forward(self, part)
                  for part in inputs.split(TOKEN_CHUNK, dim=-2)]
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=-2)


def chunked_rotary(inputs, cos, sin, unsqueeze_dim=1):
    # Installed Gemma text attention calls rotary on [batch, sequence, heads, D].
    if unsqueeze_dim != 2 or not inputs.shape[1] == cos.shape[1] == sin.shape[1]:
        raise ValueError("Candidate requires sequence-aligned Gemma text rotary inputs")
    pieces = [apply_rotary_pos_emb(part, c, s, unsqueeze_dim=2)
              for part, c, s in zip(inputs.split(TOKEN_CHUNK, dim=1),
                                   cos.split(TOKEN_CHUNK, dim=1),
                                   sin.split(TOKEN_CHUNK, dim=1))]
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)


def chunk_policy_activations(policy):
    chunk_policy_qv(policy)
    for layer in policy.text_model.layers:
        layer.mlp = ChunkedMLP(layer.mlp)
        attention = layer.self_attn
        original = type(attention).forward
        if original.__globals__.get("apply_rotary_pos_emb") is not apply_rotary_pos_emb:
            raise ValueError("Installed attention rotary binding differs")
        # Keep the installed attention bytecode and all other global bindings.
        # The copied globals belong only to this function; the installed module
        # and other models retain their original rotary function.
        forward = FunctionType(original.__code__,
            {**original.__globals__, "apply_rotary_pos_emb": chunked_rotary},
            original.__name__, original.__defaults__, original.__closure__)
        forward.__kwdefaults__ = original.__kwdefaults__
        attention.forward = MethodType(forward, attention)
    return policy


def make_chunked_activations_policy(base):
    return chunk_policy_activations(make_tiled_policy(base))
