from __future__ import annotations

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
