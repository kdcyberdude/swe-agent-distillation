"""Unqualified nested MLP checkpoint candidate; preserves the frozen chunk factory."""

import torch
from torch.utils.checkpoint import checkpoint

from qat_chunked_activations_policy_v1 import ChunkedMLP, make_chunked_activations_policy


class RecomputedMLP(ChunkedMLP):
    def __init__(self, original):
        super().__init__(original)
        if isinstance(original, ChunkedMLP):
            self._original_forward = original._original_forward

    def forward(self, inputs):
        from qat_chunked_activations_policy_v1 import TOKEN_CHUNK

        pieces = []
        for part in inputs.split(TOKEN_CHUNK, dim=-2):
            if torch.is_grad_enabled() and part.requires_grad:
                value = checkpoint(self._original_forward, self, part,
                    use_reentrant=False, preserve_rng_state=False)
            else:
                value = self._original_forward(self, part)
            pieces.append(value)
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=-2)


def recompute_policy_mlp(policy):
    for layer in policy.text_model.layers:
        if type(layer.mlp) is not ChunkedMLP:
            raise ValueError("Candidate requires the frozen chunked MLP factory")
        layer.mlp = RecomputedMLP(layer.mlp)
    return policy


def make_recomputed_mlp_policy(base):
    return recompute_policy_mlp(make_chunked_activations_policy(base))
