"""Prospective E2B GRPO scores: unchanged BF16 body, FP32 head/stable VJP.

This explicit arithmetic version is not legacy v1/v2 admission. Frozen-head
FP32 projection and stable selected-score Jacobian were component-qualified;
actual actor correspondence and a full GRPO cycle still require witnesses.
"""
from contextlib import contextmanager
import torch
from torch.utils.checkpoint import checkpoint

from e2b_grpo_native_v2 import make_policy, objective
from e2b_fp32_head_autograd_v1 import FrozenHead
from e2b_stable_selected_logprob_v1 import selected

PRECISION_FLAGS = ((torch.backends.cuda.matmul, 'allow_tf32'),
    (torch.backends.cudnn, 'allow_tf32'),
    (torch.backends.cuda.matmul, 'allow_fp16_reduced_precision_reduction'),
    (torch.backends.cuda.matmul, 'allow_bf16_reduced_precision_reduction'))


@contextmanager
def strict_head_math():
    saved = [getattr(owner, key) for owner, key in PRECISION_FLAGS]
    try:
        for owner, key in PRECISION_FLAGS: setattr(owner, key, False)
        yield
    finally:
        for (owner, key), value in zip(PRECISION_FLAGS, saved): setattr(owner, key, value)


class ScopedFrozenHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states, weight):
        with strict_head_math(): return FrozenHead.forward(ctx, states, weight)

    @staticmethod
    def backward(ctx, incoming):
        with strict_head_math(): return FrozenHead.backward(ctx, incoming)


def score_selected_actions(policy, segment, *, chunk_size=128):
    """Preserve supplied prompt/tool/compactor masks and preceding positions."""
    segment = objective.Segment.from_dict({'input_ids': segment.input_ids,
        'action_mask': segment.action_mask, 'old_logprobs': segment.old_logprobs,
        'resum_segment_index': segment.resum_segment_index})
    if chunk_size < 1: raise ValueError('Positive selected-action chunk required')
    device = next(policy.parameters()).device
    ids = torch.tensor(segment.input_ids, dtype=torch.long, device=device)
    positions = torch.tensor([i for i, active in enumerate(segment.action_mask) if active],
        dtype=torch.long, device=device)
    # Body execution/recomputation retains the caller's original precision flags.
    hidden = policy(ids.unsqueeze(0)).squeeze(0)
    scores = []
    for group in positions.split(chunk_size):
        states, targets = hidden.index_select(0, group - 1), ids.index_select(0, group)
        def one_chunk(inputs, labels):
            logits = ScopedFrozenHead.apply(inputs, policy.lm_head.weight)
            cap = policy.config.final_logit_softcapping
            if cap is not None: logits = torch.tanh(logits / cap) * cap
            return selected(logits, labels)
        scores.append(checkpoint(one_chunk, states, targets, use_reentrant=False))
    return torch.cat(scores)


def segment_loss(policy, segment, advantage, *, compaction_action_count,
                 compaction_count, chunk_size=128):
    if compaction_action_count < segment.action_count or compaction_count < 1:
        raise ValueError('Complete-group nonempty interval denominators required')
    current = score_selected_actions(policy, segment, chunk_size=chunk_size)
    old = torch.tensor([v for v, active in zip(segment.old_logprobs, segment.action_mask) if active],
        dtype=torch.float32, device=current.device)
    return objective.clipped_grpo_loss(current, old, advantage, clip_epsilon=.2) / (
        compaction_action_count * compaction_count)
