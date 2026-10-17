"""Native HF learner with the notebook's effective Unsloth BNPO objective.

The original sampler, advantage calculation and Trainer/Adam lifecycle remain
in TRL. This route is provisional until actual-input numerical and convergence
checks pass; the earlier32K SFT qualification does not qualify this cohort.
"""
from contextlib import ExitStack
from functools import partial
import sys

def load_model(plan):
    import torch
    from transformers import AutoProcessor, Gemma4ForConditionalGeneration
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    torch.manual_seed(3407)
    model = Gemma4ForConditionalGeneration.from_pretrained(plan['model_path'],
        dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True, device_map={'': 0})
    state = load_file(plan['initial_adapter'])
    # Unsloth redirects wrapped vision/audio projections to their inner Linear.
    # Derive exact qualified targets from its actual exported adapter inventory.
    targets = [name.removeprefix('base_model.model.').removesuffix('.lora_A.weight')
        for name in state if name.endswith('.lora_A.weight')]
    modules = dict(model.named_modules())
    if any(not isinstance(modules[name], torch.nn.Linear) or type(modules[name].weight) is not torch.nn.Parameter
            or modules[name].weight.dtype != torch.bfloat16 for name in targets):
        raise ValueError('The selected baseline requires plain BF16 Linear adapter targets')
    # PEFT0.18 imports a removed torchao class even for ordinary BF16 weights.
    # No torchao dispatcher can match these verified plain tensors. Bypass it
    # only during this local adapter insertion, then restore the original check.
    from peft.tuners.lora import torchao as ao
    available = ao.is_torchao_available
    ao.is_torchao_available = lambda: False
    try:
        model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, target_modules=targets,
            lora_dropout=0., bias='none', task_type='CAUSAL_LM'), autocast_adapter_dtype=False)
    finally:
        ao.is_torchao_available = available
    from peft import get_peft_model_state_dict
    if set(get_peft_model_state_dict(model)) != set(state):
        raise ValueError('Actual notebook adapter target inventory differs')
    loaded = set_peft_model_state_dict(model, state)
    if loaded.unexpected_keys:
        raise ValueError('Initial notebook adapter topology differs from the candidate')
    parameters = dict(model.named_parameters())
    for name, value in state.items():
        target = name.replace('.lora_A.weight', '.lora_A.default.weight').replace('.lora_B.weight', '.lora_B.default.weight')
        parameter = parameters[target]
        parameter.data = value.to(device=parameter.device, dtype=value.dtype)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    generate = model.generate
    def bf16_generate(*args, **kwargs):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return generate(*args, **kwargs)
    model.generate = bf16_generate
    from pathlib import Path
    tokenizer = Path(plan['initial_adapter']).parent / 'initial-tokenizer'
    if not tokenizer.is_dir():
        raise ValueError('The matched saved Unsloth tokenizer is required')
    return model, AutoProcessor.from_pretrained(tokenizer, local_files_only=True)


def bnpo(torch, logps, old, advantages, mask, count, accumulation=2, steps_per_generation=2, ref=None, beta=0.):
    """Exact selected G2/token formula from pinned Unsloth2026.10.3.

    Ratios remain differentiable when old=None, with current values detached.
    A completely truncated group contributes zero, never a0/0 or a fake update.
    """
    logps = torch.where(mask.bool(), logps, 0.)
    old = logps.detach() if old is None else torch.where(mask.bool(), old, 0.)
    ratio = (logps-old).exp()
    clipped = ratio.clamp(.8, 1.28)
    advantage = advantages.unsqueeze(1)
    per_token = -torch.minimum(ratio.clamp(max=1.5)*advantage, clipped*advantage)
    if beta:
        ref = torch.where(mask.bool(), ref, 0.)
        difference = (ref-logps).clamp(-20., 20.)
        kl = (torch.expm1(difference)-difference).clamp(-10., 10.)
        per_token = per_token + beta*kl
    if count is None:
        normalizer = mask.float().sum().clamp(min=1.) * accumulation
    else:
        normalizer = torch.as_tensor(count, device=logps.device).clamp(min=1.)
        normalizer = normalizer * accumulation / steps_per_generation
    return (per_token*mask.float()).sum() / normalizer


def guard_reference_checkpoint(torch, cached):
    """Reference scoring must not retain outputs that have no backward replay."""
    options = {key: value for key, value in cached.keywords.items() if key != 'context_fn'}
    uncached = partial(cached.func, *cached.args, **options)
    def call(*args, **kwargs):
        return (cached if torch.is_grad_enabled() else uncached)(*args, **kwargs)
    return call


def checkpoint_enabler(torch, original_enable, text, cache, stack):
    guards = []
    def enable(*args, **kwargs):
        if cache['cached_output_bytes']:
            raise RuntimeError('Cannot toggle checkpointing with an unreplayed attention graph')
        # GRPO toggles the whole model for generation/reference scoring. Keep
        # the declared nonreentrant recipe and install SAC only once.
        original_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        if not guards:
            text.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            for index in cache['selected_layer_indices']:
                layer = text.layers[index]
                cached = layer._gradient_checkpointing_func
                guards.append((layer, guard_reference_checkpoint(torch, cached)))
                stack.callback(setattr, layer, '_gradient_checkpointing_func', cached)
        for layer, guard in guards:
            layer._gradient_checkpointing_func = guard
    return enable


def install(trainer, model, result):
    import torch
    from torch.utils.checkpoint import checkpoint
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    from trl.trainer.utils import entropy_from_logits, selective_log_softmax
    from pathlib import Path
    root = Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf')
    sys.path.insert(0, str(root))
    import small_sft_bmm_attention
    import small_sft_flash_attention
    import small_sft_rmsnorm
    import small_sft_attention_cache23
    from selected_head import create as head_operation
    stack = ExitStack()
    frozen_head = head_operation(torch)
    head = model.get_base_model().lm_head
    original_head = head.forward
    head.forward = lambda hidden: frozen_head(hidden, head.weight)
    stack.callback(setattr, head, 'forward', original_head)
    result['frozen_head_precision'] = 'BF16 represented operands; FP32 accumulated logits/softcap/logsumexp; BF16 input VJP'
    stack.enter_context(small_sft_rmsnorm.binding(torch, gemma, enabled=True))
    cache = stack.enter_context(small_sft_attention_cache23.binding(torch, gemma, enabled=True,
        local_layer_count=0, max_output_bytes=2000*2**20))
    result['attention_checkpoint_cache'] = cache
    original_enable = model.gradient_checkpointing_enable
    model.gradient_checkpointing_enable = checkpoint_enabler(torch, original_enable,
        model.get_base_model().model.language_model, cache, stack)
    stack.callback(setattr, model, 'gradient_checkpointing_enable', original_enable)
    original = gemma.ALL_ATTENTION_FUNCTIONS['sdpa']
    global_op = small_sft_bmm_attention.create(torch, enabled=True)
    counters = dict(local=0, global_=0, deferred=0)
    result['native_learner_attention'] = counters
    captures = set()
    def captured(kind, q, k, v, output):
        if result['capture_operations'] and kind not in captures and output.requires_grad:
            def save(incoming):
                if kind not in captures and bool(incoming.abs().sum()):
                    from safetensors.torch import save_file
                    from protocol import sha, write
                    directory = Path(trainer.args.output_dir).parent
                    path = directory / (kind + '-attention.safetensors')
                    save_file({name: value.detach().cpu().contiguous() for name, value in
                        zip(('query', 'key', 'value', 'incoming'), (q, k, v, incoming))}, str(path))
                    metadata = dict(sha256=sha(path), kind=kind, sequence=q.shape[2],
                        allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                        allow_bf16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                        allow_fp16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)
                    write(directory / (kind + '-attention.json'), metadata)
                    result.setdefault('actual_attention_captures', {})[kind] = metadata
                    captures.add(kind)
                return incoming
            output.register_hook(save)
        return output
    fused_norm = gemma.Gemma4RMSNorm.forward
    def norm(module, inputs):
        output = fused_norm(module, inputs)
        label = 'rms' + str(inputs.shape[-1])
        if result['capture_operations'] and label not in captures and output.requires_grad:
            def save(incoming):
                if label not in captures and bool(incoming.abs().sum()):
                    from safetensors.torch import save_file
                    gradients = incoming.detach().reshape(-1, inputs.shape[-1])
                    rows = gradients.abs().amax(-1).nonzero().flatten()[:64]
                    values = dict(inputs=inputs.detach().reshape(-1, inputs.shape[-1])[rows].cpu().contiguous(),
                        incoming=gradients[rows].cpu().contiguous())
                    if module.with_scale:
                        values['weight'] = module.weight.detach().cpu().contiguous()
                    save_file(values, str(Path(trainer.args.output_dir).parent / (label+'.safetensors')))
                    captures.add(label)
                return incoming
            output.register_hook(save)
        return output
    gemma.Gemma4RMSNorm.forward = norm
    stack.callback(setattr, gemma.Gemma4RMSNorm, 'forward', fused_norm)

    def attention(module, q, k, v, mask, dropout=0., scaling=None, **kwargs):
        # This cohort generates B2 and scores unpadded B1 rows. Reference and
        # policy scoring must use the same primal even under no_grad, otherwise
        # disabling a zero adapter can introduce a spurious KL signal.
        # Cached decode and B2 generation retain their original inference path.
        if not (q.shape[0] == 1 and q.shape[2] == k.shape[2]
                and scaling == 1. and dropout == 0. and q.dtype == torch.bfloat16):
            counters['deferred'] += 1
            return original(module, q, k, v, mask, dropout=dropout, scaling=scaling, **kwargs)
        if module.is_sliding:
            counters['local'] += 1
            if mask is None:
                if q.shape[2] > 512:
                    raise ValueError('Long local attention requires its original sliding mask')
                positions = torch.arange(q.shape[2], device=q.device)
                mask = (positions[:, None] >= positions[None, :])[None, None]
            op = small_sft_flash_attention.create(torch, mask=mask, enabled=True)
            return captured('local', q, k, v, op(q, k, v)), None
        if mask is not None:
            raise ValueError('Native learner must use unpadded causal global attention')
        counters['global_'] += 1
        return captured('global', q, k, v, global_op(q, k, v)), None

    gemma.ALL_ATTENTION_FUNCTIONS['sdpa'] = attention
    stack.callback(gemma.ALL_ATTENTION_FUNCTIONS.__setitem__, 'sdpa', original)
    # Retain the stack until the process closes; no live/shared classes change.
    trainer._convergence_owned_bindings = stack

    def logps(current_model, ids, mask, keep, batch_size=None, compute_entropy=False, **kwargs):
        base = current_model.get_base_model()
        values, entropies = [], []
        prompt_length = ids.shape[1] - keep
        for row_ids, row_mask in zip(ids, mask, strict=True):
            length = int(row_mask.sum())
            if not bool(row_mask[:length].all()) or bool(row_mask[length:].any()) or length < prompt_length:
                raise ValueError('This notebook cohort requires unpadded prompts and right-padded completions')
            with torch.autocast('cuda', dtype=torch.bfloat16):
                hidden = base.model(input_ids=row_ids[:length].unsqueeze(0), use_cache=False).last_hidden_state
            actions = length - prompt_length
            selected = hidden[:, prompt_length-1:length-1, :]
            target = row_ids[prompt_length:length].unsqueeze(0)
            if actions == 0:
                zero = hidden.float().sum() * 0.
                values.append(zero.expand(1, keep))
                entropies.append(torch.zeros((1, keep), device=hidden.device))
                continue
            parts, entropy_parts = [], []
            def score(part, targets):
                logits = frozen_head(part, base.lm_head.weight)
                cap = base.config.get_text_config().final_logit_softcapping
                logits = torch.tanh(logits / cap) * cap
                logits = logits.float() / trainer.temperature
                values = selective_log_softmax(logits, targets)
                with torch.no_grad():
                    entropy = entropy_from_logits(logits) if compute_entropy else torch.zeros_like(values)
                return values, entropy
            for start in range(0, actions, 128):
                value, entropy = checkpoint(score, selected[:, start:start+128], target[:, start:start+128],
                    use_reentrant=False)
                if result['capture_operations'] and 'head' not in captures and value.requires_grad:
                    part = selected[:, start:start+128]
                    targets = target[:, start:start+128]
                    def save(incoming, part=part, targets=targets):
                        if 'head' not in captures and bool(incoming.abs().sum()):
                            from safetensors.torch import save_file
                            save_file(dict(inputs=part.detach().cpu().contiguous(),
                                incoming=incoming.detach().cpu().contiguous(),
                                targets=targets.detach().cpu().contiguous(),
                                weight=base.lm_head.weight.detach().cpu().contiguous()),
                                str(Path(trainer.args.output_dir).parent / 'head.safetensors'))
                            captures.add('head')
                        return incoming
                    value.register_hook(save)
                parts.append(value); entropy_parts.append(entropy)
            # A fully truncated response can have a zero loss mask while its
            # attention mask still describes all sampled tokens. Keep its scores.
            value = torch.cat(parts, dim=1)
            entropy = torch.cat(entropy_parts, dim=1)
            values.append(torch.nn.functional.pad(value, (0, keep-actions)))
            entropies.append(torch.nn.functional.pad(entropy, (0, keep-actions)))
        return torch.cat(values, dim=0), torch.cat(entropies, dim=0) if compute_entropy else None

    trainer._get_per_token_logps_and_entropies = logps

    def loss(current_model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs or trainer.beta != .001 or trainer.args.loss_type != 'bnpo':
            raise ValueError('Exact effective notebook BNPO/KL.001 cohort required')
        ids = torch.cat([inputs['prompt_ids'], inputs['completion_ids']], dim=1)
        mask = torch.cat([inputs['prompt_mask'], inputs['completion_mask']], dim=1)
        current, entropy = logps(current_model, ids, mask, inputs['completion_ids'].shape[1], compute_entropy=True)
        active = inputs['completion_mask']
        trainer._metrics['train']['entropy'].append(float((entropy*active).sum()/active.sum().clamp(min=1)))
        difference = (inputs['ref_per_token_logps']-current).clamp(-20., 20.)
        kl = (torch.expm1(difference)-difference).clamp(-10., 10.)
        trainer._metrics['train']['kl'].append(float((kl*active).sum()/active.sum().clamp(min=1)))
        return bnpo(torch, current, inputs.get('old_per_token_logps'), inputs['advantages'], active,
            inputs.get('num_items_in_batch'), trainer.current_gradient_accumulation_steps, trainer.args.steps_per_generation,
            ref=inputs['ref_per_token_logps'], beta=trainer.beta)

    trainer.compute_loss = loss
    result['learner_objective'] = 'Pinned Unsloth BNPO: asymmetric.2/.28 clips, delta1.5, global token normalization, KL.001 with original k3 clamps'
