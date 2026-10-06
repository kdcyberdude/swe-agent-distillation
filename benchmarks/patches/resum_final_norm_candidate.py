"""Opt-in final Gemma RMSNorm activation checkpoint for the training probe."""

from torch.utils.checkpoint import checkpoint
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm


class CheckpointedFinalNorm(Gemma4RMSNorm):
    def forward(self, hidden_states):
        return checkpoint(super().forward, hidden_states, use_reentrant=False)
