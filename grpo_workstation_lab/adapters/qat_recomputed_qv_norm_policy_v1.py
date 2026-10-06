"""Unqualified nested q/v and q-norm checkpoints on the frozen MLP candidate."""

import torch
from torch.utils.checkpoint import checkpoint

from qat_chunked_qv_policy_v1 import ChunkedLoRA, ChunkedQNorm
from qat_recomputed_mlp_policy_v1 import make_recomputed_mlp_policy


class RecomputedLoRA(ChunkedLoRA):
    def __init__(self, original):
        super().__init__(original)
        if isinstance(original, ChunkedLoRA):
            self._original_forward = original._original_forward

    def forward(self, inputs):
        from qat_chunked_qv_policy_v1 import TOKEN_CHUNK

        pieces = []
        for part in inputs.split(TOKEN_CHUNK, dim=-2):
            # Frozen first-layer inputs still require trainable LoRA gradients.
            if torch.is_grad_enabled():
                value = checkpoint(self._original_forward, self, part,
                    use_reentrant=False, preserve_rng_state=False)
            else:
                value = self._original_forward(self, part)
            pieces.append(value)
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=-2)


class RecomputedQNorm(ChunkedQNorm):
    def __init__(self, original):
        super().__init__(original)
        if isinstance(original, ChunkedQNorm):
            self._original_forward = original._original_forward
            self._original_norm = original._original_norm

    def forward(self, inputs):
        from qat_chunked_qv_policy_v1 import TOKEN_CHUNK

        pieces = []
        for part in inputs.split(TOKEN_CHUNK, dim=1):
            if torch.is_grad_enabled() and part.requires_grad:
                value = checkpoint(self._original_forward, self, part,
                    use_reentrant=False, preserve_rng_state=False)
            else:
                value = self._original_forward(self, part)
            pieces.append(value)
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)


def recompute_policy_qv_norm(policy):
    for layer in policy.text_model.layers:
        attention = layer.self_attn
        for name in ("q_proj", "v_proj"):
            original = getattr(attention, name)
            if original is not None:
                if type(original) is not ChunkedLoRA:
                    raise ValueError("Candidate requires the frozen q/v chunk factory")
                setattr(attention, name, RecomputedLoRA(original))
        if type(attention.q_norm) is not ChunkedQNorm:
            raise ValueError("Candidate requires the frozen q-norm chunk factory")
        attention.q_norm = RecomputedQNorm(attention.q_norm)
    return policy


def make_recomputed_qv_norm_policy(base):
    return recompute_policy_qv_norm(make_recomputed_mlp_policy(base))
