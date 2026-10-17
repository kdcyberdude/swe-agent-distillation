"""Replay retained nonzero-advantage G2 operands without sampling or Adam."""
from pathlib import Path


def replay(plan, output, trainer, model, result):
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file, save_file
    from contextlib import nullcontext
    from forward_trace import record
    from protocol import sha, write
    directory = Path(plan['learner_replay'])
    adapter = directory / 'learner-input-adapter.safetensors'
    loaded = set_peft_model_state_dict(model, load_file(str(adapter)))
    if loaded.unexpected_keys:
        raise ValueError('Common learner replay adapter topology differs')
    if hasattr(model, 'for_training'):
        model.for_training(use_gradient_checkpointing=trainer.args.gradient_checkpointing)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=trainer.args.gradient_checkpointing_kwargs)
    if plan.get('replay_no_checkpoint'):
        model.gradient_checkpointing_disable()
    trainer.current_gradient_accumulation_steps = 2
    model.zero_grad(set_to_none=True)
    result.update(replay_losses=[], replay_sources={}, training_updates=0,
        replay_body_checkpointing=not plan.get('replay_no_checkpoint', False),
        replay_scope='Same represented stored inputs, reference logps and adapter; accumulated learner gradients before clipping/Adam')
    result['replay_sources'][str(adapter)] = sha(adapter)
    scores = {}
    for index in range(2):
        path = directory / f'learner-input-{index}.pt'
        inputs = torch.load(path, map_location='cpu', weights_only=False)
        result['replay_sources'][str(path)] = sha(path)
        inputs = {key: value.cuda() if isinstance(value, torch.Tensor) else value for key, value in inputs.items()}
        if not bool(inputs['advantages'].abs().sum()) or not bool(inputs['completion_mask'].sum()):
            raise ValueError('Replay must contain a real nonzero-advantage learner group')
        ids = torch.cat([inputs['prompt_ids'], inputs['completion_ids']], dim=1)
        mask = torch.cat([inputs['prompt_mask'], inputs['completion_mask']], dim=1)
        with torch.no_grad(), trainer.compute_loss_context_manager(), (record(model, torch, output, result, ids) if index == 0 else nullcontext()):
            logps, _ = trainer._get_per_token_logps_and_entropies(model, ids, mask,
                inputs['completion_ids'].shape[1], batch_size=1, compute_entropy=False)
        scores[f'logps{index}'] = logps.detach().cpu().contiguous()
        scores[f'mask{index}'] = inputs['completion_mask'].detach().cpu().contiguous()
        with trainer.compute_loss_context_manager():
            loss = trainer.compute_loss(model, inputs)
        loss.backward()
        result['replay_losses'].append(float(loss.detach()))
    gradients = {name: parameter.grad.detach().cpu().contiguous()
        for name, parameter in model.named_parameters() if parameter.grad is not None}
    if not gradients or not all(bool(torch.isfinite(value).all()) for value in gradients.values()):
        raise ValueError('Replay produced missing or nonfinite learner gradients')
    save_file(gradients, str(output / 'replay-gradients.safetensors'))
    save_file(scores, str(output / 'replay-logps.safetensors'))
    result['replay_gradients_sha256'] = sha(output / 'replay-gradients.safetensors')
    result['passed'] = True
    write(output / 'result.json', result)
