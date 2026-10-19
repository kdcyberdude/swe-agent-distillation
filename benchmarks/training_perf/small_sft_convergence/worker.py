"""Default BF16 E2B SFT, full-state stages and common held-out response NLL."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time
import traceback

from protocol import boundary, configuration, corpus_digest, finished, sha, token_count, write


def run(plan, output):
    if plan.get('oracle_capture'):
        from oracle import run as qualify
        return qualify(Path(plan['oracle_capture']), output)
    output.mkdir(parents=True, exist_ok=False)
    result = dict(arm=plan['arm'], passed=False, closed=False, steps=[], evaluations=[],
                  checkpoints=[], prior_training_seconds=plan['prior_training_seconds'],
                  training_seconds=plan['prior_training_seconds'])
    write(output / 'result.json', result)
    trainer = bindings = None
    begun = time.monotonic()
    result['worker_start_monotonic'] = begun
    try:
        from unsloth import FastModel
        from unsloth.chat_templates import get_chat_template, standardize_data_formats, train_on_responses_only
        import numpy as np
        import torch
        from datasets import Dataset, load_dataset
        from importlib.metadata import version
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        from safetensors.torch import load_file, save_file
        from transformers import TrainerCallback
        from trl import SFTConfig, SFTTrainer
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        actual = [str(torch.cuda.get_device_properties(i).uuid) for i in range(torch.cuda.device_count())]
        if [x.lower().removeprefix('gpu-') for x in actual] != [x.lower().removeprefix('gpu-') for x in [plan['gpu_uuids'][1]]]:
            raise ValueError('Actual training GPU is not physicalGPU1')
        result['gpu_uuids'] = actual
        result['versions'] = {key: version(key) for key in ('torch', 'transformers', 'trl', 'unsloth', 'unsloth_zoo', 'peft', 'bitsandbytes')}
        for name, digest in plan['model_sha256'].items():
            if sha(Path(plan['model_path']) / name) != digest:
                raise ValueError('Frozen BF16 checkpoint changed: ' + name)
        if sha(plan['dataset_path']) != plan['dataset_sha256']:
            raise ValueError('Frozen FineTome source changed')
        for path, digest in plan['input_sha256'].items():
            if sha(path) != digest:
                raise ValueError('Pinned input changed: ' + path)
        model, processor = FastModel.from_pretrained(model_name=plan['model_path'], dtype=None,
            max_seq_length=1024, load_in_4bit=False, full_finetuning=False,
            device_map={'': 0}, local_files_only=True)
        model = FastModel.get_peft_model(model, finetune_vision_layers=False,
            finetune_language_layers=True, finetune_attention_modules=True,
            finetune_mlp_modules=True, r=8, lora_alpha=8, lora_dropout=0,
            bias='none', random_state=3407)
        processor = get_chat_template(processor, chat_template='gemma-4')
        tokenizer = getattr(processor, 'tokenizer', processor)
        model.config.use_cache = False
        initial = {key: value.detach().cpu().contiguous() for key, value in get_peft_model_state_dict(model).items()}
        if plan.get('initial_adapter'):
            expected = load_file(plan['initial_adapter'])
            if expected.keys() != initial.keys():
                raise ValueError('Matched adapter inventory differs')
            set_peft_model_state_dict(model, expected)
            actual_state = get_peft_model_state_dict(model)
            if any(not torch.equal(expected[key], actual_state[key].detach().cpu()) for key in expected):
                raise ValueError('Matched initial adapter was not restored exactly')
            initial = expected
        save_file(initial, str(output / 'initial-adapter.safetensors'))
        processor.save_pretrained(output / 'initial-tokenizer')
        result['initial_adapter_sha256'] = sha(output / 'initial-adapter.safetensors')
        result['model_class'] = type(model.get_base_model()).__module__ + '.' + type(model.get_base_model()).__name__
        result['device_map'] = {key: str(value) for key, value in model.hf_device_map.items()}
        result['trainable_inventory'] = [dict(name=name, shape=list(p.shape), dtype=str(p.dtype), device=str(p.device))
            for name, p in model.named_parameters() if p.requires_grad]
        result['quantization'] = None
        result['reserved_gpu_uuids'] = plan['gpu_uuids']
        raw = load_dataset('parquet', data_files=plan['dataset_path'], split='train', cache_dir=str(output / 'dataset-cache'))
        train = standardize_data_formats(raw.select(range(3000)))
        seen = {json.dumps(row['conversations'], sort_keys=True, separators=(',', ':')) for row in train}
        validation = []
        source_ids = []
        candidates = standardize_data_formats(raw.select(range(3000, min(6000, len(raw)))))
        for index, item in enumerate(candidates, start=3000):
            identity = json.dumps(item['conversations'], sort_keys=True, separators=(',', ':'))
            if identity not in seen:
                seen.add(identity)
                validation.append(item)
                source_ids.append(index)
            if len(validation) == 288:
                break
        def format_rows(examples):
            return dict(text=[processor.apply_chat_template(conversation, tokenize=False,
                add_generation_prompt=False).removeprefix('<bos>') for conversation in examples['conversations']])
        train = train.map(format_rows, batched=True)
        validation = Dataset.from_list(validation).map(format_rows, batched=True)
        args = SFTConfig(**configuration(plan['notebook_path'], output / 'trainer', bool(plan['pilot_steps'])))
        # No max_length override: retain the actual installed notebook default.
        trainer = SFTTrainer(model=model, processing_class=processor, train_dataset=train,
                             eval_dataset=validation, args=args)
        trainer = train_on_responses_only(trainer)
        if trainer.accelerator.num_processes != 1:
            raise ValueError('Notebook comparison requires one process and global batch4')
        result['actual_global_batch'] = trainer.args.train_batch_size * trainer.args.gradient_accumulation_steps
        if result['actual_global_batch'] != 4:
            raise ValueError('Trainer changed the notebook effective global batch4')
        result['effective_configuration'] = trainer.args.to_dict()
        result['train_corpus_sha256'] = corpus_digest(trainer.train_dataset)
        result['validation_corpus_sha256'] = corpus_digest(trainer.eval_dataset)
        result['validation_source_ids'] = source_ids
        result['train_rows'] = len(trainer.train_dataset)
        result['train_supervised_tokens'] = sum(token_count(row) for row in trainer.train_dataset)
        result['actual_token_lengths'] = dict(min=min(len(row['input_ids']) for row in trainer.train_dataset),
            max=max(len(row['input_ids']) for row in trainer.train_dataset),
            total=sum(len(row['input_ids']) for row in trainer.train_dataset))
        result['allocated_after_load_bytes'] = [torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count())]
        result['reserved_after_load_bytes'] = [torch.cuda.memory_reserved(i) for i in range(torch.cuda.device_count())]
        write(output / 'corpus-audit.json', {key: result[key] for key in ('train_corpus_sha256',
            'validation_corpus_sha256', 'validation_source_ids', 'train_rows', 'train_supervised_tokens', 'actual_token_lengths')})
        write(output / 'validation.json', [dict(source_index=index, **{key: row[key] for key in ('input_ids', 'labels')})
            for index, row in zip(source_ids, trainer.eval_dataset, strict=True)])
        write(output / 'result.json', result)
        if plan['arm'] == 'optimized':
            from optimized import install
            bindings = install(model, result, output if plan['pilot_steps'] else None)
        from arithmetic import recipe, useful_flops
        result['arithmetic'] = recipe(json.loads((Path(plan['model_path'])/'config.json').read_text()), result['trainable_inventory'])
        if plan.get('capacity_screen'):
            longest = sorted(range(len(trainer.train_dataset)),
                key=lambda i: len(trainer.train_dataset[i]['input_ids']), reverse=True)[:4]
            result['capacity_screen_rows'] = longest
            result['capacity_screen_lengths'] = [len(trainer.train_dataset[i]['input_ids']) for i in longest]
            trainer.train_dataset = trainer.train_dataset.select(longest)
        trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
        input_device = model.get_input_embeddings().weight.device
        original_training_step = trainer.training_step
        def observed_training_step(current_model, inputs, *args, **kwargs):
            identity = hashlib.sha256()
            for key in ('input_ids', 'labels'):
                identity.update(inputs[key].detach().cpu().numpy().tobytes())
            lengths = [int(row.sum()) for row in inputs['attention_mask']]
            targets = int(inputs['labels'][:, 1:].ne(-100).sum())
            result.setdefault('training_inputs', []).append(dict(step=trainer.state.global_step,
                sha256=identity.hexdigest(), input_tokens=int(inputs['attention_mask'].sum()),
                examples=len(lengths), token_lengths=lengths, target_tokens=targets,
                useful_matrix_flops_estimate=useful_flops(result['arithmetic'], lengths, targets)))
            loss = original_training_step(current_model, inputs, *args, **kwargs)
            value = float(loss.detach())
            if not np.isfinite(value):
                raise ValueError('Nonfinite actual training loss, before Trainer logging filters')
            result['training_inputs'][-1]['trainer_loss_contribution'] = value
            return loss
        trainer.training_step = observed_training_step
        def synchronize():
            for device in range(torch.cuda.device_count()):
                torch.cuda.synchronize(device)
        def evaluate(elapsed, step, count=32, qualification=False, matched=False):
            # Evaluation has no stochastic effect on the resumed learner stream.
            state = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
            started = time.monotonic()
            was_training = model.training
            model.eval()
            if bindings:
                bindings.pause()
            scores = []
            try:
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    indices = list(range(32, 288)) if qualification else list(range(count))
                    for index in indices:
                        row = trainer.eval_dataset[index]
                        targets = token_count(row)
                        if not targets:
                            scores.append(dict(source_index=source_ids[index], target_tokens=0, nll_sum=0.))
                            continue
                        inputs = {key: torch.tensor([row[key]], device=input_device) for key in ('input_ids', 'labels')}
                        inputs['attention_mask'] = torch.ones_like(inputs['input_ids'])
                        loss = model(**inputs).loss
                        value = float(loss)
                        if not np.isfinite(value):
                            raise ValueError('Nonfinite common held-out loss')
                        scores.append(dict(source_index=source_ids[index], target_tokens=targets, nll_sum=value*targets))
                synchronize()
            finally:
                if bindings and bindings.active:
                    bindings.resume()
                model.train(was_training)
                random.setstate(state[0]); np.random.set_state(state[1])
                torch.set_rng_state(state[2]); torch.cuda.set_rng_state_all(state[3])
            denominator = sum(row['target_tokens'] for row in scores)
            if not denominator:
                raise ValueError('Held-out response masks contain no targets')
            record = dict(step=step, training_seconds=elapsed, rows=scores,
                kind='matched_qualification' if matched else 'qualification' if qualification else 'monitor',
                evaluation_start_monotonic=started, evaluation_end_monotonic=time.monotonic(),
                target_tokens=denominator, response_nll=sum(row['nll_sum'] for row in scores)/denominator,
                evaluation_seconds=time.monotonic()-started, scorer='Same original Unsloth attention, loss, response labels, BF16 weights and evaluator in both arms')
            result['evaluations'].append(record)
            write(output / 'result.json', result)
            return record

        class Audit(TrainerCallback):
            pm_request_index = 0
            pm_block = 0
            def pm(self, action):
                if not plan.get('hardware_counters'):
                    return
                index = self.pm_request_index
                write(output.parent/('pm-request-'+str(index)+'.json'), dict(action=action, block=self.pm_block))
                release = output.parent/('pm-release-'+str(index)+'.json')
                deadline = time.monotonic()+120
                while not release.exists():
                    if time.monotonic() >= deadline:
                        raise TimeoutError('PM rendezvous failed: '+action)
                    time.sleep(.1)
                if not json.loads(release.read_text())['passed']:
                    raise ValueError('PM rendezvous rejected')
                self.pm_request_index += 1
            def begin_interval(self, elapsed):
                self.pm('start')
                self.interval = dict(block=self.pm_block, start_monotonic=time.monotonic(),
                                     prior_training_seconds=elapsed)
            def end_interval(self, elapsed, now):
                self.interval.update(end_monotonic=now, training_seconds=elapsed)
                result.setdefault('training_intervals', []).append(self.interval)
                self.pm('stop')
                self.pm_block += 1
            def on_train_begin(self, args, state, control, **kwargs):
                if bindings:
                    bindings.activate()
                self.begin_interval(plan['prior_training_seconds'])
                self.started = self.interval['start_monotonic']
                result['training_start_monotonic'] = self.started
                self.paused = 0.
                self.next_snapshot = boundary(plan['prior_training_seconds'])
                self.resume_rng = None
                if plan.get('resume_checkpoint'):
                    from resume import differences
                    checkpoint = Path(plan['resume_checkpoint'])
                    errors = dict(adapter=differences(load_file(str(checkpoint / 'adapter_model.safetensors')),
                        {key: value.detach().cpu() for key, value in get_peft_model_state_dict(model).items()}),
                        optimizer=differences(torch.load(checkpoint / 'optimizer.pt', map_location='cpu', weights_only=False), kwargs['optimizer'].state_dict()),
                        scheduler=differences(torch.load(checkpoint / 'scheduler.pt', map_location='cpu', weights_only=False), kwargs['lr_scheduler'].state_dict()))
                    result['restored_state'] = dict(exact=not any(errors.values()), mismatches=errors)
                    if any(errors.values()):
                        raise ValueError('Full adapter/Adam/scheduler continuation differs: ' + str(errors))
                    self.resume_rng = torch.load(checkpoint / 'all-cuda-rng.pt', map_location='cpu', weights_only=True)
            def on_step_begin(self, args, state, control, **kwargs):
                if self.resume_rng is not None:
                    # Trainer restores CUDA0 for a single process. Restore every
                    # other model-shard generator before the first learner call.
                    torch.cuda.set_rng_state_all(self.resume_rng)
                    result['all_cuda_rng_restored_exact'] = all(torch.equal(a, b) for a, b in
                        zip(self.resume_rng, torch.cuda.get_rng_state_all(), strict=True))
                    self.resume_rng = None
                self.step_started = time.monotonic()
            def on_pre_optimizer_step(self, args, state, control, **kwargs):
                self.learning_rate = kwargs['optimizer'].param_groups[0]['lr']
                self.before = {name: p.detach().cpu().clone() for name, p in trainable.items()}
                gradients = [p.grad for p in trainable.values() if p.grad is not None]
                if not gradients or any(not bool(torch.isfinite(g).all()) for g in gradients):
                    raise ValueError('Missing or nonfinite learner gradients')
                self.gradient_norm = sum(float(g.float().square().sum()) for g in gradients)**.5
            def on_step_end(self, args, state, control, **kwargs):
                synchronize()
                now = time.monotonic()
                elapsed = plan['prior_training_seconds'] + now - self.started - self.paused
                result['training_seconds'] = elapsed
                delta = sum(float((p.detach().cpu().float()-self.before[name].float()).square().sum()) for name, p in trainable.items())**.5
                if any(not bool(torch.isfinite(p).all()) for p in trainable.values()):
                    raise ValueError('Nonfinite learner parameters')
                result['steps'].append(dict(step=state.global_step, training_seconds=elapsed,
                    start_monotonic=self.step_started, end_monotonic=now,
                    cycle_seconds=now-self.step_started, gradient_norm=self.gradient_norm,
                    parameter_delta_l2=delta, learning_rate=self.learning_rate,
                    next_learning_rate=kwargs['optimizer'].param_groups[0]['lr'],
                    new_gradient_update=self.gradient_norm > 0 and delta > 0,
                    peak_allocated_bytes=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())],
                    peak_reserved_bytes=[torch.cuda.max_memory_reserved(i) for i in range(torch.cuda.device_count())]))
                stop = finished(plan, len(result['steps']), elapsed)
                due = elapsed >= self.next_snapshot
                repeatability_checkpoint = bool(plan['pilot_steps']) and state.global_step == 2
                matched = state.global_step == plan.get('quality_match_step')
                if due or stop or repeatability_checkpoint or matched:
                    paused = now
                    self.end_interval(elapsed, now)
                    trainer._save_checkpoint(trainer.model, trial=None)
                    checkpoint = output / 'trainer' / ('checkpoint-' + str(state.global_step))
                    torch.save(torch.cuda.get_rng_state_all(), checkpoint / 'all-cuda-rng.pt')
                    result['latest_checkpoint'] = str(checkpoint)
                    record = dict(step=state.global_step, training_seconds=elapsed,
                        requested_boundary=self.next_snapshot if due else None, path=str(checkpoint))
                    result['checkpoints'].append(record)
                    if due or stop:
                        evaluate(elapsed, state.global_step)
                        if elapsed >= 900 and not plan['pilot_steps']:
                            final_quality = evaluate(elapsed, state.global_step, qualification=True)
                            final_quality['matches_baseline_update'] = matched
                    if matched and not (stop and elapsed >= 900):
                        evaluate(elapsed, state.global_step, qualification=True, matched=True)
                    record['export_and_evaluation_seconds'] = time.monotonic()-paused
                    record['pause_start_monotonic'] = paused
                    if not stop:
                        self.begin_interval(elapsed)
                    record['pause_end_monotonic'] = time.monotonic()
                    record['export_and_evaluation_seconds'] = record['pause_end_monotonic']-paused
                    self.paused += record['export_and_evaluation_seconds']
                    while elapsed >= self.next_snapshot:
                        self.next_snapshot += 600
                if stop:
                    result['training_end_monotonic'] = now
                    control.should_training_stop = True
                write(output / 'result.json', result)
            def on_log(self, args, state, control, logs=None, **kwargs):
                result.setdefault('logs', []).append(dict(step=state.global_step,
                    training_seconds=result['training_seconds'], **(logs or {})))
                write(output / 'result.json', result)
        trainer.add_callback(Audit())
        if not plan.get('resume_checkpoint'):
            evaluate(0., 0)
        if plan.get('resume_checkpoint'):
            from resume import restore_adapter
            restore_adapter(model, Path(plan['resume_checkpoint']))
        trainer.train(resume_from_checkpoint=plan.get('resume_checkpoint'))
        if bindings and (not bindings.stats['local'] or not bindings.stats['global_']
                or not bindings.stats['checkpoint_cache']['reused_forward_calls']):
            raise ValueError('Optimized attention/cache did not execute; no optimization measurement')
        result['passed'] = bool(result.get('latest_checkpoint')) and bool(result['steps'])
        if not plan['pilot_steps'] and result['training_seconds'] < 900:
            raise ValueError('Trainer stopped before900 training seconds')
        result['ended_by_wall_clock'] = result['training_seconds'] >= plan['prior_training_seconds']+plan['segment_seconds']
    except BaseException as error:
        result.update(passed=False, error=type(error).__name__ + ': ' + str(error), traceback=traceback.format_exc())
    finally:
        if bindings:
            bindings.close()
        result.update(closed=True, whole_worker_seconds=time.monotonic()-begun,
                      worker_end_monotonic=time.monotonic())
        write(output / 'result.json', result)
        # Let the passive200ms sampler bracket the recorded worker endpoint.
        time.sleep(.5)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(run(json.loads(args.plan.read_text()), args.output))
