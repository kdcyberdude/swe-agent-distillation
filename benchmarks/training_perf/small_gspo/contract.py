"""Pure CPU contracts for the original sequence GSPO objective."""


def group_assignment(balanced=False):
    # Swap the original GPU0/A and GPU3/B groups. The three original B groups
    # move to GPUs0/1/5; their group identity and independent RNG stream follow.
    return [3, 1, 2, 0, 4, 5] if balanced else list(range(6))


def generation_slices(rank, batched=False):
    batch = 2 if batched and rank in (0, 1, 5) else 1
    return [slice(start, start+batch) for start in range(0, 8, batch)]


def validate_config(config):
    expected = dict(importance_sampling_level='sequence', loss_type='grpo', beta=0.,
        epsilon=.0003, epsilon_high=.0004, delta=None, num_generations=8,
        gradient_accumulation_steps=8, generation_batch_size=48, steps_per_generation=8,
        per_device_train_batch_size=1, num_iterations=1, temperature=1., top_p=1., top_k=0,
        max_completion_length=1024, mask_truncated_completions=False,
        learning_rate=5e-5, weight_decay=.001, warmup_steps=2, use_liger_kernel=False)
    for name, value in expected.items():
        if config.get(name) != value:
            raise ValueError('Original GSPO configuration differs: ' + name)


def sequence_loss(torch, logps, old, advantage, mask):
    """One ratio/clip per response, equal response weights; masked NaNs are inert."""
    valid = mask.bool()
    count = valid.sum(-1)
    if bool((count == 0).any()):
        raise ValueError('Every sampled response needs at least one valid token')
    difference = torch.where(valid, logps, 0.) - torch.where(valid, old, 0.)
    ratio = (difference.sum(-1)/count).exp()
    return -torch.minimum(ratio*advantage, ratio.clamp(.9997, 1.0004)*advantage).mean()
