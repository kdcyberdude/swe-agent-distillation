"""CPU-qualified sparse-loss prototype; no production learner admission."""
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'benchmarks'))


def chain_loss(policy, chain, device):
    """One causal forward, retaining each original head chunk and loss weight.

    A verified exact_prefix_training_chain_CPU_plan_v2 must precede integration.
    This component neither validates native receipts nor marks calls accumulated.
    """
    import torch
    from resum_training import selected_logprobs, clipped_grpo_loss

    tokens, positions, calls = chain['input_ids'], chain['action_positions'], chain['call_slices']
    if (not calls or not tokens or len(tokens) > 32768
        or any(type(token) is not int or token < 0 for token in tokens)
        or any(type(pos) is not int or not 1 <= pos < len(tokens) for pos in positions)
        or positions != sorted(set(positions))):
        raise ValueError('Exact nonempty causal context and sparse actions required')
    cursor = 0
    for call in calls:
        start, end = call['action_slice']
        old, current = call['old_logprobs'], call['current_native_logprobs']
        if (start != cursor or not start < end <= len(positions)
            or positions[start:end] != call['original_action_positions']
            or [tokens[pos] for pos in positions[start:end]] != call['original_action_token_ids']
            or len(old) != end-start or len(current) != end-start
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in old + current)
            or type(call['compaction_action_count']) is not int or call['compaction_action_count'] < end-start
            or type(call['compaction_count']) is not int or call['compaction_count'] < 1
            or type(call['advantage']) not in (int, float) or not math.isfinite(call['advantage'])):
            raise ValueError('Original action slices, finite values and interval weights required')
        cursor = end
    if cursor != len(positions):
        raise ValueError('Every sparse action must belong to one original call')
    ids = torch.tensor(tokens, dtype=torch.long, device=device)
    hidden = policy(ids.unsqueeze(0)).squeeze(0)
    loss = None
    for call in calls:
        # Keep original calls separate here: combining head chunks could change M.
        selected = torch.tensor(call['original_action_positions'], dtype=torch.long, device=device)
        surrogate = selected_logprobs(hidden, policy.lm_head, ids, selected,
            chunk_size=128, softcap=policy.config.final_logit_softcapping)
        native = torch.tensor(call['current_native_logprobs'], dtype=torch.float32, device=device)
        behavior = torch.tensor(call['old_logprobs'], dtype=torch.float32, device=device)
        if not torch.isfinite(surrogate).all():
            raise ValueError('Custom derivative surrogate must be finite')
        current = native + (surrogate - surrogate.detach())
        term = clipped_grpo_loss(current, behavior, call['advantage'], clip_epsilon=.2) / (
            call['compaction_action_count'] * call['compaction_count'])
        loss = term if loss is None else loss + term
    return loss
