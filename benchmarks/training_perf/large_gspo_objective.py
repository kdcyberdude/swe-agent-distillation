"""Equal-response GSPO, equations 5–7 of arXiv:2507.18071v2."""


def sequence_loss(new, old, advantage, *, epsilon_low=3e-4, epsilon_high=4e-4):
    """One complete response owns one length-normalized ratio and clip decision.

    The caller averages responses across the full rollout batch. Never divide
    this scalar by response length again, or clip vocabulary/token chunks.
    """
    if new.ndim != 1 or old.shape != new.shape or new.numel() == 0:
        raise ValueError('Matching nonempty complete-response log probabilities required')
    if not 0 < epsilon_low < 1 or not 0 < epsilon_high < 1:
        raise ValueError('Positive sequence clipping bounds below one required')
    ratio = (new - old.detach()).mean().exp()
    clipped = ratio.clamp(1 - epsilon_low, 1 + epsilon_high)
    return -(ratio * advantage).minimum(clipped * advantage)
