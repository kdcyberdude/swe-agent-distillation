"""32K/r32 six-rank Unsloth/TRL adaptation of the copied official notebooks."""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import time
import traceback

from common import COMPLETION, CONTEXT, GROUP, PROMPT, RANK, SECONDS, forward_flops, geometry, learner_flops, pack, reward, write


def run(plan, output):
    rank = int(os.environ['RANK'])
    # Each DDP process can initialize CUDA contexts only on its assigned card.
    # Global RANK/WORLD_SIZE retain all six participants; Accelerate addresses
    # the sole visible card as cuda0 in each process.
    os.environ['CUDA_VISIBLE_DEVICES'] = plan['gpu_uuids'][rank]
    os.environ['LOCAL_RANK'] = '0'
    cores = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, cores[rank * 4:rank * 4 + 4])
    for key, directory in [('UNSLOTH_COMPILE_LOCATION', 'unsloth'), ('TRITON_CACHE_DIR', 'triton'),
                           ('TORCHINDUCTOR_CACHE_DIR', 'inductor'), ('CUDA_CACHE_PATH', 'cuda')]:
        os.environ[key] = '/output/cache/rank' + str(rank) + '/' + directory
    os.environ['UNSLOTH_RETURN_LOGITS'] = '1'
    output.mkdir(parents=True, exist_ok=False)
    result = dict(model=plan['name'], rank=rank, passed=False, closed=False, steps=[], events=[],
                  context=CONTEXT, lora_rank=RANK, group_size=GROUP, objective='GRPO', beta=0.,
                  mfu_kind='architecture estimate; not hardware FLOP counters',
                  started_utc=datetime.now(timezone.utc).isoformat())
    restores = []
    def publish():
        write(output / 'result.json', result)
    try:
        from unsloth import FastLanguageModel, FastVisionModel
        import torch
        import torch.distributed as dist
        from datasets import Dataset
        from trl import GRPOConfig, GRPOTrainer
        from transformers import TrainerCallback
        from importlib.metadata import version
        torch.cuda.set_device(0)
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        torch.manual_seed(3407)
        result['versions'] = {x: version(x) for x in ('torch', 'transformers', 'trl', 'unsloth', 'peft')}
        result['gpu_uuid'] = str(torch.cuda.get_device_properties(0).uuid)
        loader = FastVisionModel if plan['family'] == 'gemma4' else FastLanguageModel
        model, processor = loader.from_pretrained(model_name=plan['model_path'], local_files_only=True,
            max_seq_length=CONTEXT, load_in_4bit=plan['four_bit'], fast_inference=False,
            device_map={'': 0}, offload_embedding=plan['family']=='gpt_oss', use_gradient_checkpointing='unsloth')
        model = loader.get_peft_model(model, r=RANK, lora_alpha=plan['alpha'],
            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
            use_gradient_checkpointing='unsloth', random_state=3407)
        if plan['family'] in ('gemma4','gpt_oss'):
            # Only the large untied input-side table moves. CPU lookup returns
            # the same represented rows to the decoder; all linear work stays
            # on the assigned GPU and the tied output head stays on CUDA.
            from unsloth.models.vision import offload_input_embedding
            tables = ([model.get_input_embeddings()] if plan['family']=='gpt_oss' else
                [module for name,module in model.named_modules()
                 if name.endswith('embed_tokens_per_layer') and isinstance(module,torch.nn.Embedding)])
            if tables[0].weight.data_ptr()==model.get_output_embeddings().weight.data_ptr():
                raise ValueError('Frozen host lookup must not move a tied output head')
            if len(tables) != 1 or any(p.requires_grad for table in tables for p in table.parameters()):
                raise ValueError('Expected one frozen untied per-layer embedding table')
            table = tables[0]
            probe_ids = torch.linspace(0, table.num_embeddings-1, 64, device=0).long()
            with torch.no_grad():
                represented = table(probe_ids).detach().cpu()
            moved = offload_input_embedding(model, embeddings=tables)
            with torch.no_grad():
                if not torch.equal(table(probe_ids).cpu(), represented):
                    raise ValueError('Frozen per-layer lookup changed after offload')
            ignored = [name for name, p in model.named_parameters() if p.device.type=='cpu']
            if any(p.requires_grad for p in model.parameters() if p.device.type=='cpu'):
                raise ValueError('Every trainable LoRA tensor must remain on CUDA')
            torch.nn.parallel.DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(model, ignored)
            result['frozen_input_table_offload'] = dict(bytes=moved, ignored_frozen_parameters=ignored,
                output_head_device=str(model.get_output_embeddings().weight.device),
                represented_lookup_exact=True, sampled_rows=64)
        tokenizer = getattr(processor, 'tokenizer', processor)
        if plan['family'] == 'gpt_oss':
            native_template = tokenizer.apply_chat_template
            def low_effort_template(*args, **kwargs):
                kwargs['reasoning_effort'] = 'low'
                return native_template(*args, **kwargs)
            tokenizer.apply_chat_template = low_effort_template
            result['reasoning_effort'] = 'low'
        tokenizer.padding_side = 'left'
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        if plan['family'] == 'gemma4':
            spec = importlib.util.spec_from_file_location('native_attention', plan['attention_binding'])
            attention = importlib.util.module_from_spec(spec); spec.loader.exec_module(attention)
            restores.append(attention.install(torch, result, plan['attention_proofs']))
            if plan.get('e2b_local_window'):
                import e2b_local_attention
                restores.append(e2b_local_attention.install(torch,result,output))
        if plan['family'] == 'gpt_oss':
            import gpt_attention
            result['gpt_attention_forward_gate'] = gpt_attention.qualify(torch, 0)
            restores.append(gpt_attention.install(model, result))
            import gpt_masks
            restores.append(gpt_masks.install(torch,result))
            import qat_cache
            restores.append(qat_cache.install(torch,result))
            import gpt_bias
            restores.append(gpt_bias.install(torch, model, result, output))
            import gpt_mlp
            restores.append(gpt_mlp.install(torch, model, result, output))
            import gpt_train
            restores.append(gpt_train.install(torch,model,result,output))
            import gpt_projection
            restores.append(gpt_projection.install(torch,model,result,output))
        trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
        if not trainable or any('lora_' not in name for name in trainable):
            raise ValueError('Only rank32 LoRA may be optimized')
        if any(config.r != RANK for config in model.peft_config.values()):
            raise ValueError('Rank32 contract violated')
        lora_parameters = sum(p.numel() for p in trainable.values())
        result['trainable_parameters'] = lora_parameters
        config = json.loads((Path(plan['model_path']) / 'config.json').read_text())
        shape = geometry(config)
        active_lora = trainable
        if plan['family'] == 'gemma4':
            active_lora = {n: p for n, p in trainable.items() if '.language_model.' in n}
            if not active_lora:
                raise ValueError('Cannot identify the actually used text LoRA tensors')
        lora_parameters = sum(p.numel() * (config['num_experts_per_tok']/config['num_local_experts']
            if plan['family']=='gpt_oss' and '.experts.' in n else 1.) for n, p in active_lora.items())
        result['useful_active_lora_parameter_equivalents'] = lora_parameters
        result['lora_tensor_inventory'] = [dict(name=n, shape=list(p.shape), parameters=p.numel(),
                                               used_by_text=n in active_lora) for n, p in trainable.items()]
        raw = [json.loads(line) for line in Path(plan['dataset_path']).read_text().splitlines() if line]
        packed = [pack(row, tokenizer) for row in raw]
        # Six distinct distributed slots, with identical original source IDs.
        dataset = Dataset.from_list([packed[i % len(packed)][0] for i in range(12)])
        result['dataset'] = [x[2] for x in packed]
        result['dataset_sha256'] = plan['dataset_sha256']
        args = GRPOConfig(output_dir=str(output / 'trainer'), learning_rate=5e-5,
            optim='adamw_8bit', per_device_train_batch_size=1, gradient_accumulation_steps=GROUP,
            num_generations=GROUP, steps_per_generation=GROUP, num_iterations=1,
            max_steps=100000, warmup_steps=0, lr_scheduler_type='constant',
            max_completion_length=COMPLETION, loss_type='grpo', beta=0., epsilon=.2,
            temperature=1., top_p=1., top_k=0, mask_truncated_completions=False,
            gradient_checkpointing=True, ddp_find_unused_parameters=True,
            ddp_broadcast_buffers=False, ddp_timeout=600, remove_unused_columns=False,
            shuffle_dataset=False, logging_steps=1, save_strategy='no', report_to='none',
            seed=3407, disable_tqdm=True)
        if hasattr(args, 'max_prompt_length'):
            args.max_prompt_length = CONTEXT - COMPLETION
        class Audit(TrainerCallback):
            def on_step_begin(self, args, state, control, **kwargs):
                if plan['family'] in ('gemma4','gpt_oss') and tables[0].weight.device.type!='cpu':
                    raise ValueError('Trainer moved the frozen input table back to CUDA')
                self.started = time.monotonic()
                self.cursor = len(result['events'])
            def on_pre_optimizer_step(self, args, state, control, **kwargs):
                if plan['family']=='gpt_oss':
                    import unsloth_zoo.gradient_checkpointing as checkpointing
                    buffers=checkpointing.CPU_BUFFERS or []
                    result['checkpoint_host_memory']=dict(
                        cpu_buffer_count=len(buffers),
                        cpu_buffer_bytes=sum(b.untyped_storage().nbytes() for b in buffers if b is not None),
                        public_checkpoint=torch.utils.checkpoint.checkpoint.__name__,
                        inner_checkpoint='pristine PyTorch nonreentrant',
                        rss_kib=int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines()
                                         if line.startswith('VmRSS:'))))
                self.before = {n: p.detach().float().cpu().clone() for n, p in trainable.items()}
                gradients = [p.grad for p in trainable.values() if p.grad is not None]
                self.finite = bool(gradients) and all(bool(torch.isfinite(g).all()) for g in gradients)
                self.gradient_norm = sum(float(g.float().square().sum()) for g in gradients) ** .5
                if not self.finite:
                    raise ValueError('Nonfinite or absent learner gradients')
            def on_step_end(self, args, state, control, **kwargs):
                torch.cuda.synchronize()
                delta = sum(float((p.detach().float().cpu() - self.before[n]).square().sum())
                            for n, p in trainable.items()) ** .5
                row = dict(step=int(state.global_step), start=self.started, end=time.monotonic(),
                           gradient_norm=self.gradient_norm, parameter_delta_l2=delta,
                           finite_gradients=self.finite, finite_parameters=all(bool(torch.isfinite(p).all()) for p in trainable.values()),
                           learning_rate=float(kwargs['optimizer'].param_groups[0]['lr']),
                           useful_update=delta > 0 and self.gradient_norm > 0,
                           event_cursor=self.cursor)
                self.before.clear()
                result['steps'].append(row)
                if state.global_step == 1:
                    dist.barrier()
                    if rank == 0:
                        write(Path('/output/measurement-request.json'), dict(seconds=SECONDS))
                    deadline = time.monotonic() + 45
                    while not Path('/output/measurement-ready.json').exists():
                        if time.monotonic() >= deadline:
                            raise TimeoutError('All-six counter startup')
                        time.sleep(.1)
                    ready = json.loads(Path('/output/measurement-ready.json').read_text())
                    if not ready['all_six_ready']:
                        raise RuntimeError(ready)
                    dist.barrier()
                    begin = torch.tensor(time.monotonic() if rank == 0 else 0., dtype=torch.float64, device=0)
                    dist.broadcast(begin, 0)
                    result['measurement_start'] = float(begin)
                    result['measurement_end'] = float(begin) + SECONDS
                    row['warmup'] = True
                elif time.monotonic() >= result['measurement_end']:
                    control.should_training_stop = True
                publish()
        audit = Audit()
        original_generate = model.generate
        def generate(*positional, **kwargs):
            if positional:
                if len(positional) != 1 or 'input_ids' in kwargs:
                    raise ValueError('Unexpected generation input convention')
                kwargs['input_ids'] = positional[0]
            ids = kwargs['input_ids']; batch = ids.shape[0]
            if ids.shape[1] + COMPLETION > CONTEXT:
                raise ValueError('Actual prompt plus generation exceeds32K')
            if kwargs.get('return_dict_in_generate') or kwargs.get('output_scores'):
                raise ValueError('TRL generation must return token IDs')
            outputs = []
            joint=plan.get('e2b_batched_generation',False)
            if joint and batch!=GROUP:
                raise ValueError('Expected the original two-response generation group')
            for i in range(1 if joint else batch):
                selected=slice(None) if joint else slice(i,i+1)
                call = {k: v[selected] if isinstance(v, torch.Tensor) and v.ndim and v.shape[0] == batch else v
                        for k, v in kwargs.items()}
                call['synced_gpus'] = False
                start = time.monotonic()
                tokens = original_generate(**call)
                torch.cuda.synchronize()
                from generation import lengths
                generated=lengths(torch,tokens,ids.shape[1],model.generation_config.eos_token_id)
                prompts=[int(row.sum()) for row in call.get('attention_mask',torch.ones_like(call['input_ids']))]
                flop=0
                for prompt_tokens,completion_tokens in zip(prompts,generated,strict=True):
                    flop+=forward_flops(shape,prompt_tokens,head_tokens=1)
                    if completion_tokens>1:
                        flop+=forward_flops(shape,completion_tokens-1,prefix=prompt_tokens)
                result['events'].append(dict(phase='generation', start=start, end=time.monotonic(),
                    prompt_tokens=sum(prompts),completion_tokens=sum(generated),
                    per_response_prompt_tokens=prompts,per_response_completion_tokens=generated,
                    generation_batch=len(generated),useful_flops_estimate=flop))
                outputs.append(tokens)
            longest = max(x.shape[1] for x in outputs)
            return torch.cat([torch.nn.functional.pad(x, (0, longest-x.shape[1]), value=tokenizer.pad_token_id)
                              for x in outputs], dim=0)
        model.generate = generate
        class PlacedTrainer(GRPOTrainer):
            def _move_model_to_device(self, model, device):
                if plan['family'] not in ('gemma4','gpt_oss'):
                    return super()._move_model_to_device(model, device)
                # The decoder and LoRA are already on this rank's card. A
                # blanket .to() would undo the frozen input-table placement.
        trainer = PlacedTrainer(model=model, processing_class=tokenizer, reward_funcs=reward,
                              args=args, train_dataset=dataset, callbacks=[audit])
        if plan['family'] == 'gpt_oss':
            restores.append(gpt_train.install_offload(torch,model,result))
        if plan['family'] in ('gemma4','gpt_oss'):
            trainer.accelerator.device_placement = False
        if trainer.accelerator.num_processes != 6:
            raise ValueError('Six actual training ranks required')
        native_loss = trainer.compute_loss
        pending_work = []
        def compute_loss(model, inputs, *positional, **kwargs):
            start = time.monotonic()
            prompt_tokens = int(inputs['prompt_mask'].sum())
            completion_tokens = int(inputs['completion_mask'].sum())
            loss = native_loss(model, inputs, *positional, **kwargs)
            torch.cuda.synchronize()
            pending_work.append(dict(phase='learner', start=start, end=time.monotonic(),
                prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                useful_flops_estimate=learner_flops(shape, prompt_tokens, completion_tokens, lora_parameters),
                advantage_nonzero=bool((inputs['advantages'] != 0).any())))
            torch.save({k:v.detach().cpu() for k, v in inputs.items() if isinstance(v, torch.Tensor)},
                       output / ('learner-input-' + str(len(result['events'])) + '.pt'))
            return loss
        trainer.compute_loss = compute_loss
        native_step = trainer.training_step
        def training_step(*positional, **kwargs):
            start = time.monotonic()
            value = native_step(*positional, **kwargs)
            torch.cuda.synchronize()
            row = pending_work.pop()
            row.update(end=time.monotonic())
            result['events'].append(row)
            return value
        trainer.training_step = training_step
        native_logps = trainer._get_per_token_logps_and_entropies
        def policy_logps(model, input_ids, attention_mask, logits_to_keep, *positional, **kwargs):
            started = time.monotonic()
            scoring = not torch.is_grad_enabled()
            value = native_logps(model, input_ids, attention_mask, logits_to_keep, *positional, **kwargs)
            if scoring:
                torch.cuda.synchronize()
                work = sum(forward_flops(shape, int(mask.sum()), head_tokens=logits_to_keep)
                           for mask in attention_mask)
                result['events'].append(dict(phase='policy_evaluation', start=started,
                    end=time.monotonic(), useful_flops_estimate=work))
            return value
        trainer._get_per_token_logps_and_entropies = policy_logps
        # Keep identical seeded LoRA initialization, then use independent
        # stochastic rollout streams on the six data-parallel ranks.
        torch.manual_seed(3407 + rank)
        result['rollout_seed'] = 3407 + rank
        trainer.train()
        result['passed'] = (time.monotonic() >= result['measurement_end']
                            and any(s['useful_update'] for s in result['steps'][1:]))
        result['trainer_metrics'] = trainer.state.log_history
        if rank == 0:
            model.save_pretrained(output / 'final_adapter')
            torch.save(dict(optimizer=trainer.optimizer.state_dict(), scheduler=trainer.lr_scheduler.state_dict(),
                            torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()),
                       output / 'optimizer_rng.pt')
    except BaseException as error:
        result.update(error=type(error).__name__ + ': ' + str(error), traceback=traceback.format_exc())
    finally:
        for restore in reversed(restores):
            restore()
        result['closed'] = True
        publish()
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    raise SystemExit(run(plan, args.output / ('rank' + os.environ['RANK'])))
