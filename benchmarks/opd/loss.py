"""Sampled-span on-policy distillation objective.

With a shared tokenizer every span is one token and this is the SWE-OPD
sampled-token loss (their Eq. 5):

    A_i     = stop_gradient(log q_i(y_i) - log p_i(y_i))
    ratio_i = p_i(y_i) / p_behavior_i(y_i)
    loss_i  = -ratio_i * A_i

Across tokenizers the action is a span: the same text under both models. Its
log-probability is the sum of its native token log-probabilities under each
model, so A and the ratio are exact for that text. The group loss is the sum of
span losses divided by the number of supervised student tokens (their Eq. 3).
"""
import torch


def span_terms(student_logp, behavior_logp, token_span, teacher_span_logp, span_weight, clip, ppo=False,
               advantage_clip=0.):
    """Per-token gradient coefficients and group-summable statistics.

    student_logp, behavior_logp: [N] log-probabilities of the sampled tokens under
    the current and the sampling policy. token_span: [N] span index of each token.
    teacher_span_logp, span_weight: [S]; weight 0 removes a span from the loss.

    Returns (coefficient, stats). The loss gradient is
    d/dtheta sum_i coefficient_i * log p_i(y_i), which equals the gradient of
    sum_s -ratio_s * A_s wherever ratio_s is inside `clip`; outside it the weight
    is the clipped ratio (truncated importance sampling, no PPO minimum).

    With `ppo`, the PPO minimum instead (as SWE-OPD's sampled-token loss, eps 0.2): a span whose ratio is
    already past the band in the direction its advantage pushes gets no gradient, so a policy that has moved
    away from the one that sampled the group is not pushed further.

    With `advantage_clip` C, a span's advantage is held within C per student token of the span (-C*n to C*n);
    the advantage statistics stay those of the unclipped values.
    """
    student_logp = student_logp.detach().double()
    spans = teacher_span_logp.numel()
    zero = torch.zeros(spans, dtype=torch.double, device=student_logp.device)
    current = zero.index_add(0, token_span, student_logp)
    behavior = zero.index_add(0, token_span, behavior_logp.double())
    tokens = zero.index_add(0, token_span, torch.ones_like(student_logp))
    advantage = teacher_span_logp.double() - current
    ratio = (current - behavior).exp()
    clipped = ratio.clamp(*clip) if clip else ratio
    weight = span_weight.double()
    if ppo and clip:
        frozen = ((ratio > clip[1]) & (advantage > 0)) | ((ratio < clip[0]) & (advantage < 0))
        clipped = torch.where(frozen, torch.zeros_like(ratio), ratio)
    raw = advantage
    if advantage_clip:
        advantage = advantage.clamp(-advantage_clip * tokens, advantage_clip * tokens)
    coefficient = (-(clipped * advantage * weight))[token_span].float()
    kept = weight > 0
    token_gap = (student_logp - behavior_logp.double()).abs()
    stats = dict(
        loss_sum=(-(clipped * advantage * weight)).sum().item(),
        tokens=(tokens * weight).sum().item(), spans=kept.sum().item(),
        masked_tokens=(tokens * (1 - weight)).sum().item(),
        teacher_logp_sum=(teacher_span_logp.double() * weight).sum().item(),
        student_logp_sum=(current * weight).sum().item(),
        advantage_min=raw[kept].min().item() if kept.any() else 0.,
        advantage_max=raw[kept].max().item() if kept.any() else 0.,
        advantage_clipped=((raw != advantage) & kept).sum().item(),
        ratio_min=ratio[kept].min().item() if kept.any() else 1.,
        ratio_max=ratio[kept].max().item() if kept.any() else 1.,
        ratio_clipped=((ratio != clipped) & kept).sum().item(),
        behavior_gap_sum=token_gap.sum().item(), behavior_gap_max=token_gap.max().item() if token_gap.numel() else 0.,
        multi_token_spans=((tokens > 1) & kept).sum().item())
    return coefficient, stats


def reference_loss(student_logp, behavior_logp, token_span, teacher_span_logp, span_weight):
    """The printed form, differentiable through the ratio. For tests and audits."""
    zero = torch.zeros(teacher_span_logp.numel(), dtype=student_logp.dtype, device=student_logp.device)
    current = zero.index_add(0, token_span, student_logp)
    behavior = zero.index_add(0, token_span, behavior_logp.to(student_logp.dtype))
    advantage = (teacher_span_logp.to(student_logp.dtype) - current).detach()
    return (-(current - behavior).exp() * advantage * span_weight.to(student_logp.dtype)).sum()


def merge_stats(total, part):
    """Fold one microbatch's statistics into the group totals."""
    for key, value in part.items():
        if key.endswith('_min'):
            total[key] = min(total.get(key, value), value)
        elif key.endswith('_max'):
            total[key] = max(total.get(key, value), value)
        else:
            total[key] = total.get(key, 0) + value
    return total
