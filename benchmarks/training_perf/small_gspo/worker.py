"""Source-pinned six-rank E2B GSPO; profiling never qualifies throughput."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback

import dataset as cohort
from common import forward_flops, geometry, learner_flops, write
from generation import lengths


def run(plan, output):
    rank = int(os.environ['RANK'])
    os.environ['CUDA_VISIBLE_DEVICES'] = plan['gpu_uuids'][rank]
    os.environ['LOCAL_RANK'] = '0'
    cores = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, cores[rank*4:rank*4+4])
    for key, name in [('UNSLOTH_COMPILE_LOCATION', 'unsloth'), ('TRITON_CACHE_DIR', 'triton'),
                      ('TORCHINDUCTOR_CACHE_DIR', 'inductor'), ('CUDA_CACHE_PATH', 'cuda')]:
        os.environ[key] = '/output/cache/rank' + str(rank) + '/' + name
    os.environ['UNSLOTH_RETURN_LOGITS'] = '1'
    output.mkdir(parents=True, exist_ok=False)
    result = dict(model='gemma4-E2B-GSPO-' + plan['candidate'], rank=rank, passed=False,
        closed=False, steps=[], events=[], reward_groups=[], objective='GSPO',
        started_utc=datetime.now(timezone.utc).isoformat(),
        diagnostic=plan['profile'] or plan.get('profile_generation', False),
        training_quality_qualified=False)
    restores = []
    def publish():
        write(output / 'result.json', result)
    def event(phase, start, **values):
        result['events'].append(dict(phase=phase, start=start, end=time.monotonic(), **values))
    publish()
    try:
        from unsloth import FastVisionModel
        import torch
        import torch.distributed as dist
        from datasets import concatenate_datasets
        from trl import GRPOConfig, GRPOTrainer
        from transformers import LogitsProcessorList, TrainerCallback
        from importlib.metadata import version
        torch.cuda.set_device(0)
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        torch.manual_seed(3407)
        torch.backends.cuda.matmul.allow_tf32 = False
        result['versions'] = {x: version(x) for x in ('torch', 'transformers', 'trl', 'unsloth', 'peft')}
        result['gpu_uuid'] = str(torch.cuda.get_device_properties(0).uuid)
        if result['gpu_uuid'].lower().removeprefix('gpu-') != plan['gpu_uuids'][rank].lower().removeprefix('gpu-'):
            raise ValueError('Actual physical GPU differs from queue assignment')
        torch.cuda.set_per_process_memory_fraction((30 if rank in (0, 1, 5) else 23)*2**30 /
            torch.cuda.get_device_properties(0).total_memory)
        model, processor = FastVisionModel.from_pretrained(model_name=plan['model_path'],
            local_files_only=True, max_seq_length=32768, load_in_4bit=False,
            fast_inference=False, device_map={'': 0}, use_gradient_checkpointing=True)
        model = FastVisionModel.get_peft_model(model, r=32, lora_alpha=64,
            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
            use_gradient_checkpointing=True, random_state=3407)
        trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
        if len(trainable) != 706 or sum(p.numel() for p in trainable.values()) != 59719680:
            raise ValueError('Original complete rank32 seven-projection adapter inventory changed')
        # Frozen untied lookup placement changes no represented embedding rows.
        from unsloth.models.vision import offload_input_embedding
        tables = [m for n, m in model.named_modules() if n.endswith('embed_tokens_per_layer')]
        if len(tables) != 1 or any(p.requires_grad for p in tables[0].parameters()):
            raise ValueError('One frozen untied per-layer input table required')
        table = tables[0]
        ids = torch.linspace(0, table.num_embeddings-1, 64, device=0).long()
        with torch.no_grad():
            before = table(ids).cpu()
        moved = offload_input_embedding(model, embeddings=tables)
        with torch.no_grad():
            if not torch.equal(table(ids).cpu(), before):
                raise ValueError('Frozen host lookup changed represented rows')
        ignored = [n for n, p in model.named_parameters() if p.device.type == 'cpu']
        torch.nn.parallel.DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(model, ignored)
        result['frozen_input_table_offload'] = dict(bytes=moved, represented_lookup_exact=True)
        tokenizer = getattr(processor, 'tokenizer', processor)
        tokenizer.padding_side = 'left'
        args = GRPOConfig(output_dir=str(output / 'trainer'), learning_rate=5e-5,
            optim='adamw_8bit', weight_decay=.001, per_device_train_batch_size=1,
            gradient_accumulation_steps=8, num_generations=8, steps_per_generation=8,
            num_iterations=1, max_steps=100000,
            importance_sampling_level='sequence', loss_type='grpo', beta=0.,
            epsilon=.0003, epsilon_high=.0004, delta=None,
            temperature=1., top_p=1., top_k=0, max_completion_length=1024,
            mask_truncated_completions=False, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={'use_reentrant': False},
            ddp_find_unused_parameters=True, ddp_broadcast_buffers=False, ddp_timeout=900,
            remove_unused_columns=False, shuffle_dataset=False, logging_steps=1,
            save_strategy='no', report_to='none', seed=3407, disable_tqdm=True,
            use_liger_kernel=False)
        cohort.DATASET = Path(plan['dataset_path'])
        scope = dict(training_args=args)
        dataset = concatenate_datasets([cohort.prepare_dataset(scope, processor, model, result)]*3)
        from contract import group_assignment
        assignment = group_assignment(plan.get('balanced_groups', False))
        dataset = dataset.select(assignment)
        result['original_group_assignment'] = assignment
        args.generation_batch_size = 48
        result['dataset'] = result['common_dataset']['rows']
        config = json.loads((Path(plan['model_path']) / 'config.json').read_text())
        shape = geometry(config)
        active_lora = sum(p.numel() for n, p in trainable.items() if '.language_model.' in n)
        result['active_lora_parameters'] = active_lora
        import attention
        restores.append(attention.install(torch, result, plan['attention_proofs']))
        import e2b_local_attention
        restores.append(e2b_local_attention.install(torch, result, output))
        from safetensors.torch import save_file
        from peft import get_peft_model_state_dict
        save_file({n: p.detach().cpu().contiguous() for n, p in get_peft_model_state_dict(model).items()},
                  str(output / 'initial-adapter.safetensors'))
        processor.save_pretrained(output / 'initial-tokenizer')
        reward_values = {}
        def recorded_reward(name):
            function = getattr(cohort, name)
            def reward(completions, answer, original_id, **kwargs):
                started = time.monotonic()
                values = function(completions, answer=answer, **kwargs)
                reward_values[name] = values
                event('reward', started, useful_flops_estimate=0)
                if name == 'mcqa_calibration':
                    totals = torch.tensor([reward_values[n] for n in scope['REWARD_NAMES']], dtype=torch.float32).sum(0)
                    row = dict(step=int(trainer.state.global_step), original_id=original_id,
                        completions=[cohort.completion_text(c) for c in completions],
                        components=dict(reward_values), total_rewards=totals.tolist(),
                        zero_variance=bool(totals.std() == 0))
                    result['reward_groups'].append(row)
                    with (output / 'rollouts.jsonl').open('a') as stream:
                        stream.write(json.dumps(row, allow_nan=False) + '\n')
                return values
            reward.__name__ = name
            return reward
        class Audit(TrainerCallback):
            def on_step_begin(self, args, state, control, **kwargs):
                if table.weight.device.type != 'cpu':
                    raise ValueError('Trainer moved the frozen host lookup')
                self.started = time.monotonic()
                self.cursor = len(result['events'])
            def on_pre_optimizer_step(self, args, state, control, **kwargs):
                self.before = {n: p.detach().cpu().clone() for n, p in trainable.items()}
                gradients = [p.grad for p in trainable.values() if p.grad is not None]
                self.norm = sum(float(g.float().square().sum()) for g in gradients)**.5
                self.finite = bool(gradients) and all(bool(torch.isfinite(g).all()) for g in gradients)
                if not self.finite:
                    raise ValueError('Nonfinite or absent learner gradients')
                if optimization is not None and self.norm > 0 and len(result['steps']) >= 1:
                    if set(optimization['gates']) != {'local', 'global'}:
                        raise ValueError('Nonzero candidate update requires both fresh attention VJP gates')
                self.lr = float(kwargs['optimizer'].param_groups[0]['lr'])
            def on_step_end(self, args, state, control, **kwargs):
                torch.cuda.synchronize()
                delta = sum(float((p.detach().cpu()-self.before[n]).float().square().sum())
                            for n, p in trainable.items())**.5
                self.before.clear()
                finite = all(bool(torch.isfinite(p).all()) for p in trainable.values())
                if not finite:
                    raise ValueError('Nonfinite updated adapter')
                row = dict(step=int(state.global_step), start=self.started, end=time.monotonic(),
                    gradient_norm=self.norm, parameter_delta_l2=delta, learning_rate=self.lr,
                    finite_gradients=self.finite, finite_parameters=finite,
                    useful_update=delta > 0 and self.norm > 0 and self.lr > 0, event_cursor=self.cursor)
                result['steps'].append(row)
                print(json.dumps(dict(event='cycle', rank=rank, **row)), flush=True)
                if plan['mode'] == 'pilot':
                    control.should_training_stop = state.global_step >= plan['pilot_steps']
                elif state.global_step == 3:
                    dist.barrier()
                    if rank == 0:
                        write(Path('/output/measurement-request.json'), dict(seconds=900))
                    deadline = time.monotonic() + 45
                    while not Path('/output/measurement-ready.json').exists():
                        if time.monotonic() > deadline:
                            raise TimeoutError('All-six counter startup')
                        time.sleep(.1)
                    if not json.loads(Path('/output/measurement-ready.json').read_text())['all_six_ready']:
                        raise RuntimeError('Counter startup failed')
                    dist.barrier()
                    begin = torch.tensor(time.monotonic() if rank == 0 else 0., dtype=torch.float64, device=0)
                    dist.broadcast(begin, 0)
                    result.update(measurement_start=float(begin), measurement_end=float(begin)+900)
                elif result.get('measurement_end') and time.monotonic() >= result['measurement_end']:
                    control.should_training_stop = True
                publish()
        original_generate = model.generate
        generation_observer = None
        if plan.get('profile_generation'):
            from generation_profile import Observer
            generation_observer = Observer(torch, model.get_base_model(), output, result, trace=rank in (0, 2))
        from behavior import Group, Recorder
        behavior = Group()
        def generate(*positional, **kwargs):
            if positional:
                if len(positional) != 1 or 'input_ids' in kwargs:
                    raise ValueError('Unexpected generation arguments')
                kwargs['input_ids'] = positional[0]
            ids = kwargs['input_ids']
            if ids.shape[0] != 8 or ids.shape[1]+1024 > 32768:
                raise ValueError('Original G8/32K generation contract required')
            if behavior.rows:
                raise ValueError('Every response must be consumed before sampling the next G8 group')
            outputs = []
            retained = []
            from contract import generation_slices
            batched = plan.get('batch_5090', False) and len(result['steps']) >= 1
            for selected in generation_slices(rank, batched):
                call = {k: v[selected] if isinstance(v, torch.Tensor) and v.ndim and v.shape[0] == 8 else v
                        for k, v in kwargs.items()}
                call['synced_gpus'] = False
                recorder = Recorder(torch, ids.shape[1])
                call['logits_processor'] = LogitsProcessorList([*(call.get('logits_processor') or []), recorder])
                started = time.monotonic()
                with (generation_observer.capture(len(result['steps']), selected.start)
                      if generation_observer is not None else nullcontext()), \
                     (decode_graph.binding(torch, model, result, output)
                      if plan.get('decode_graph') else nullcontext()):
                    tokens = original_generate(**call)
                sampled_logps = recorder.finish(tokens)
                torch.cuda.synchronize()
                effective_config = call.get('generation_config', model.generation_config)
                eos_ids = call.get('eos_token_id', effective_config.eos_token_id)
                generated = lengths(torch, tokens, ids.shape[1], eos_ids)
                for row, count in enumerate(generated):
                    completion = tokens[row, ids.shape[1]:ids.shape[1]+count]
                    old = sampled_logps[row, :count]
                    if not bool(torch.isfinite(old).all()):
                        raise ValueError('Native sampled behavior log probabilities are nonfinite')
                    behavior.add(call['input_ids'][row], completion, old)
                    retained.append(dict(prompt_ids=call['input_ids'][row].cpu(),
                        completion_ids=completion.cpu(), sampling_logps=old.cpu()))
                torch.save(retained[-len(generated):], output /
                    f'behavior-call-{len(result["steps"])}-{selected.start}.pt')
                del sampled_logps
                prompts = [int(row.sum()) for row in call['attention_mask']]
                flop = sum(forward_flops(shape, prompt, head_tokens=1)
                    + (forward_flops(shape, count-1, prefix=prompt) if count > 1 else 0)
                    for prompt, count in zip(prompts, generated, strict=True))
                event('generation', started, useful_flops_estimate=flop,
                    prompt_tokens=sum(prompts), completion_tokens=sum(generated),
                    per_response_prompt_tokens=prompts, per_response_completion_tokens=generated,
                    response_indices=list(range(selected.start, selected.stop)), generation_batch=len(generated))
                outputs.append(tokens)
            torch.save(retained, output / ('behavior-group-'+str(len(result['steps']))+'.pt'))
            longest = max(t.shape[1] for t in outputs)
            return torch.cat([torch.nn.functional.pad(t, (0, longest-t.shape[1]), value=tokenizer.pad_token_id)
                              for t in outputs])
        model.generate = generate
        if plan.get('decode_graph'):
            import decode_graph
        class PlacedTrainer(GRPOTrainer):
            def _move_model_to_device(self, model, device):
                pass  # Frozen untied table was explicitly placed above.
        trainer = PlacedTrainer(model=model, processing_class=processor,
            reward_funcs=[recorded_reward(n) for n in scope['REWARD_NAMES']], args=args,
            train_dataset=dataset, callbacks=[Audit()])
        trainer.accelerator.device_placement = False
        optimization = None
        if plan['candidate'] in ('bmm', 'score'):
            import optimized_attention
            optimization, restore = optimized_attention.install(torch, result, output,
                retain_full=plan.get('retain_attention_inputs', False), provider=plan['candidate'])
            restores.append(restore)
        if plan.get('grouped_decode'):
            import grouped_decode_binding
            _, restore = grouped_decode_binding.install(torch, result, output)
            restores.append(restore)
        from contract import validate_config
        validate_config(trainer.args.to_dict())
        if trainer.accelerator.num_processes != 6:
            raise ValueError('All six actual DDP ranks required')
        result['effective_config'] = trainer.args.to_dict()
        native_loss, native_step = trainer.compute_loss, trainer.training_step
        import head_precision
        namespace = vars(sys.modules[GRPOTrainer.__module__])
        head_name = 'chunked_hidden_states_selective_log_softmax'
        original_head = namespace[head_name]
        scoped_head, remove_head_hooks = head_precision.wrap(torch, original_head, result)
        namespace[head_name] = scoped_head
        def restore_head():
            remove_head_hooks()
            if namespace[head_name] is not scoped_head:
                raise RuntimeError('Owned native head precision scope changed')
            namespace[head_name] = original_head
        restores.append(restore_head)
        pending = []
        profile_context = None
        def compute_loss(model, inputs, *positional, **kwargs):
            nonlocal profile_context
            torch.save({k: v.detach().cpu() for k, v in inputs.items() if isinstance(v, torch.Tensor)},
                       output / ('raw-learner-input-' + str(len(result['events'])) + '.pt'))
            if inputs.get('old_per_token_logps') is not None:
                raise ValueError('This single-iteration recipe supplies the actual sampled behavior probabilities')
            if inputs['completion_ids'].shape[0] != 1:
                raise ValueError('The original B1 learner contract is required')
            count = int(inputs['completion_mask'][0].sum())
            old = behavior.take(torch, inputs['prompt_ids'][0], inputs['completion_ids'][0], count)
            old = torch.nn.functional.pad(old, (0, inputs['completion_ids'].shape[1]-count)).to(inputs['completion_ids'].device)
            inputs = dict(inputs, old_per_token_logps=old.unsqueeze(0))
            result['behavior_probability_source'] = 'Native sampled token scores; full-response sequence GSPO ratio'
            optimized = optimization is not None and (not plan.get('profile_warmup') or len(result['steps']) >= 1)
            if optimized:
                optimized_attention.validate_batch(torch, inputs)
                optimization['learner'] = True
            prompt, completion = int(inputs['prompt_mask'].sum()), int(inputs['completion_mask'].sum())
            if len(pending):
                raise RuntimeError('Learner event was not consumed')
            pending.append(dict(start=time.monotonic(), prompt_tokens=prompt, completion_tokens=completion,
                attention=plan['candidate'] if optimized else 'baseline',
                useful_flops_estimate=learner_flops(shape, prompt, completion, active_lora),
                advantage_nonzero=bool((inputs['advantages'] != 0).any())))
            if len(result['steps']) < 1:
                torch.save({k: v.detach().cpu() for k, v in inputs.items() if isinstance(v, torch.Tensor)},
                           output / ('learner-input-' + str(len(result['events'])) + '.pt'))
            profiled = (rank == plan['profile_rank'] and not result.get('profile_written')
                and ((plan['profile'] and len(result['steps']) == 1)
                     or (plan.get('profile_warmup') and not result['steps'])))
            if profiled:
                profile_context = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA], record_shapes=True)
                profile_context.__enter__()
            return native_loss(model, inputs, *positional, **kwargs)
        trainer.compute_loss = compute_loss
        def training_step(*positional, **kwargs):
            nonlocal profile_context
            try:
                value = native_step(*positional, **kwargs)
                torch.cuda.synchronize()
            finally:
                if profile_context is not None:
                    profile_context.__exit__(*sys.exc_info())
            if optimization is not None:
                optimization['learner'] = False
            event('learner', **pending.pop())
            if profile_context is not None:
                number = len([e for e in result['events'] if e['phase'] == 'learner'])
                profile_context.export_chrome_trace(str(output / f'learner-{number}.trace.json'))
                (output / f'learner-{number}.profile.txt').write_text(profile_context.key_averages().table(
                    sort_by='self_cuda_time_total', row_limit=40))
                result['profile_written'] = True
                profile_context = None
            publish()
            return value
        trainer.training_step = training_step
        torch.manual_seed(3407+assignment[rank])
        result['rollout_seed'] = 3407+assignment[rank]
        trainer.train()
        result['passed'] = (len(result['steps']) >= plan['pilot_steps'] if plan['mode'] == 'pilot'
            else time.monotonic() >= result.get('measurement_end', float('inf')))
        if rank == 0:
            model.save_pretrained(output / 'final-adapter')
            torch.save(dict(optimizer=trainer.optimizer.state_dict(), scheduler=trainer.lr_scheduler.state_dict(),
                torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()), output / 'optimizer-rng.pt')
        result['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
    except BaseException as error:
        result.update(error=type(error).__name__ + ': ' + str(error), traceback=traceback.format_exc())
    finally:
        for restore in reversed(restores):
            restore()
        result['closed'] = True
        publish()
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(run(json.loads(args.plan.read_text()), args.output / ('rank'+os.environ['RANK'])))
