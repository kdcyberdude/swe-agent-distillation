"""Bound the full-sequence RMSNorm temporaries exposed by the actual 32k backward."""

import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm

import qat_bf16_recomputed_policy_v4 as prior

TOKEN_CHUNK = 1024
bf16_lora_forward, init_policy = prior.bf16_lora_forward, prior.init_policy


class RecomputedRMSNorm(Gemma4RMSNorm):
    def __init__(self, original):
        torch.nn.Module.__init__(self)
        self.eps, self.with_scale = original.eps, original.with_scale
        if self.with_scale:
            self.weight = original.weight

    def forward(self, inputs):
        pieces = []
        for part in inputs.split(TOKEN_CHUNK, dim=1):
            if torch.is_grad_enabled() and part.requires_grad:
                value = checkpoint(Gemma4RMSNorm.forward, self, part,
                    use_reentrant=False, preserve_rng_state=False)
            else:
                value = Gemma4RMSNorm.forward(self, part)
            pieces.append(value)
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)


def make_policy(base):
    policy = prior.make_policy(base)
    # q_norm already uses the reviewed token-chunked recomputation wrapper.
    for parent in list(policy.text_model.modules()):
        for name, module in list(parent.named_children()):
            if type(module) is Gemma4RMSNorm:
                setattr(parent, name, RecomputedRMSNorm(module))
    return policy
