"""Compare actual G2 sampling probabilities with the real learner scorer."""
import time

from protocol import sha, write


def alignment(torch, behavior, learner, mask):
    left, right = behavior[mask].double(), learner[mask].double()
    if not len(left) or not bool(torch.isfinite(left).all() and torch.isfinite(right).all()):
        raise ValueError('Missing/nonfinite active behavior or learner likelihoods')
    difference = right-left
    ratio = difference.exp()
    relative_probability = float((right.exp()-left.exp()).norm()/left.exp().norm().clamp(min=1e-30))
    rms_ratio = float((ratio-1).square().mean().sqrt())
    return dict(active_tokens=len(left), mean_absolute_log_ratio=float(difference.abs().mean()),
        log_ratio_quantiles=torch.quantile(difference, torch.tensor([0., .01, .5, .99, 1.], dtype=torch.float64)).tolist(),
        probability_relative_l2=relative_probability, ratio_rms_deviation=rms_ratio,
        ratio_outside_original_clip_fraction=float(((ratio < .8) | (ratio > 1.28)).double().mean()),
        diagnostic_requires_review=rms_ratio > .01,
        diagnostic_scope='One-percent RMS probability-ratio diagnostic, not a FP64 accuracy or quality gate')


def audit(plan, output, model, tokenizer, trainer, result):
    import torch
    from pathlib import Path
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file, save_file
    from resume_state import restore_default_adapter, differences
    checkpoint = Path(plan['evaluation_checkpoint'])
    restored = restore_default_adapter(model, checkpoint)
    ids = torch.tensor([result['prompt_token_ids']]*2, device='cuda', dtype=torch.long)
    prompt = ids.shape[1]
    model.gradient_checkpointing_disable()
    model.eval()
    torch.manual_seed(150000)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    with torch.no_grad():
        generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
            generation_config=trainer.generation_config, use_cache=True,
            return_dict_in_generate=True, output_scores=True)
        sequences = generated.sequences
        length = sequences.shape[1]-prompt
        if sequences.shape[0] != 2 or len(generated.scores) != length:
            raise ValueError('Likelihood audit requires actual G2 generation scores')
        behavior = torch.stack([scores.float().softmax(-1).gather(1,
            sequences[:, prompt+index:prompt+index+1]).squeeze(1).log()
            for index, scores in enumerate(generated.scores)], dim=1)
    torch.cuda.synchronize()
    generation_seconds = time.monotonic()-started
    eos = sequences[:, prompt:] == trainer.eos_token_id
    ends = torch.where(eos.any(-1), eos.int().argmax(-1)+1, length)
    mask = torch.arange(length, device='cuda')[None, :] < ends[:, None]
    behavior = behavior.masked_fill(~mask, 0.)
    del generated
    model.train()
    model.gradient_checkpointing_enable()
    attention = torch.cat([torch.ones_like(ids), mask.long()], dim=1)
    started = time.monotonic()
    learner, _ = trainer._get_per_token_logps_and_entropies(model, sequences, attention, length,
        compute_entropy=False)
    values = learner.detach().masked_fill(~mask, 0.)
    # Consume the real learner checkpoint graph without applying an optimizer
    # update. SAC outputs cannot be left awaiting a backward replay.
    has_gradient = learner.requires_grad
    if has_gradient:
        learner.masked_fill(~mask, 0.).sum().backward()
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    scorer_seconds = time.monotonic()-started
    metrics = alignment(torch, behavior.cpu(), values.cpu(), mask.cpu())
    errors = differences(load_file(str(checkpoint / 'adapter_model.safetensors')),
        get_peft_model_state_dict(model))
    if errors:
        raise ValueError('Likelihood-only audit changed trained parameters')
    save_file(dict(input_ids=sequences.cpu().contiguous(), attention_mask=attention.cpu().contiguous(),
        behavior_logps=behavior.cpu().contiguous(), learner_logps=values.cpu().contiguous(),
        completion_mask=mask.cpu().contiguous()), str(output / 'likelihood-inputs.safetensors'))
    result.update(passed=True, training_updates=0, parameters_unchanged=True,
        likelihood_audit=dict(scope='Actual G2 sampler versus teacher-forced learner, common trained adapter; no rewards or optimizer updates',
            sampling_seed=150000, checkpoint_sha256=sha(checkpoint / 'adapter_model.safetensors'),
            restored=restored, generation_with_probability_extraction_seconds=generation_seconds,
            scorer_with_cleanup_backward_seconds=scorer_seconds,
            scorer_had_gradient=has_gradient, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(), metrics=metrics))
    write(output / 'result.json', result)
