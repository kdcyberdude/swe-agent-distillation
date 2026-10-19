"""Official E2B Sudoku GRPO with real checkpoints at ten-minute boundaries."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import importlib.util
import io
import json
import os
from pathlib import Path
import time
import traceback

from protocol import config, namespace, notebook, sha, write


def run(plan, output):
    output.mkdir(parents=True, exist_ok=False)
    result = dict(arm=plan['arm'], passed=False, closed=False, steps=[], evaluations=[],
                  started_utc=datetime.now(timezone.utc).isoformat(), training_seconds=0.,
                  capture_operations=bool(plan.get('pilot_steps', 0)))
    write(output / 'result.json', result)
    trainer = None
    try:
        if plan['arm'] == 'unsloth':
            from unsloth import FastVisionModel
        import numpy as np
        import torch
        from datasets import Dataset
        from transformers import TrainerCallback
        from trl import GRPOConfig, GRPOTrainer
        from importlib.metadata import version
        from safetensors.torch import save_file
        from peft import get_peft_model_state_dict
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        torch.cuda.set_device(0)
        result['versions'] = {key: version(key) for key in ('torch', 'transformers', 'trl', 'unsloth', 'peft')}
        result['gpu_uuid'] = str(torch.cuda.get_device_properties(0).uuid)
        if result['gpu_uuid'].lower().removeprefix('gpu-') != plan['gpu_uuid'].lower().removeprefix('gpu-'):
            raise ValueError('Actual GPU differs from the matched allocation')
        for name, digest in plan.get('model_sha256', {}).items():
            if sha(Path(plan['model_path']) / name) != digest:
                raise ValueError('Shared model/tokenizer bytes changed: ' + name)
        for path, digest in plan.get('checkpoint_sha256', {}).items():
            if sha(path) != digest:
                raise ValueError('Retained resume/evaluation checkpoint changed: ' + path)
        result['model_sha256'] = plan['model_sha256']
        helper_path = Path('/env/venv/lib/python3.12/site-packages/unsloth_zoo/rl_environments.py')
        if sha(helper_path) != plan['helper_sha256']:
            raise ValueError('Pinned notebook reward helper changed')
        spec = importlib.util.spec_from_file_location('official_rl_environments', helper_path)
        helpers = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helpers)
        # Jupyter retains cell source for inspect.getsource. Do the same so the
        # official timeout decorator selects its original signal backend.
        import linecache
        from protocol import CELLS
        upstream = notebook(plan['notebook_path'])
        for index in CELLS:
            text = ''.join(upstream['cells'][index]['source'])
            filename = f'{plan["notebook_path"]}:cell{index}'
            linecache.cache[filename] = (len(text), None, text.splitlines(True), filename)
        scope = namespace(plan['notebook_path'], {name: getattr(helpers, name) for name in
            ('execute_with_time_limit', 'check_python_modules', 'create_locked_down_function')})
        if plan['arm'] == 'unsloth':
            model, tokenizer = FastVisionModel.from_pretrained(model_name=plan['model_path'],
                max_seq_length=4096, load_in_4bit=False, fast_inference=False, local_files_only=True)
            model = FastVisionModel.get_peft_model(model, r=32, lora_alpha=64,
                target_modules=scope_targets(), use_gradient_checkpointing='unsloth', random_state=3407)
        else:
            from candidate import load_model
            model, tokenizer = load_model(plan)
        # Preserve the exact notebook dataset construction and prompt/template.
        scope.update(tokenizer=tokenizer, Dataset=Dataset)
        cell = ''.join(notebook(plan['notebook_path'])['cells'][41]['source'])
        with redirect_stdout(io.StringIO()):
            exec(compile(cell, 'official-notebook:cell41', 'exec'), scope)
        completion = 4096 - (scope['maximum_length'] + 1)
        inner = getattr(tokenizer, 'tokenizer', tokenizer)
        prompt_ids = inner.apply_chat_template(scope['dataset'][0]['prompt'], tokenize=True,
            add_generation_prompt=True, return_dict=False)
        arguments = config(plan['notebook_path'], completion, plan['max_steps'], output / 'trainer')
        arguments.update(plan.get('effective_defaults', {}))
        if plan.get('warmup_steps') is not None:
            # Transformers5.8 maps deprecated warmup_ratio onto warmup_steps,
            # overriding an explicit integer when both are supplied.
            arguments.pop('warmup_ratio', None)
            arguments['warmup_steps'] = plan['warmup_steps']
        args = GRPOConfig(**arguments)
        if plan.get('warmup_steps') is not None and args.get_warmup_steps(plan['max_steps']) != plan['warmup_steps']:
            raise ValueError('The installed constructor changed the declared warmup schedule')
        if plan['arm'] != 'unsloth':
            args.gradient_checkpointing_kwargs = {'use_reentrant': False}
        result.update(prompt_tokens=len(prompt_ids), notebook_maximum_length=scope['maximum_length'],
            prompt_token_ids=prompt_ids, max_completion_length=completion,
            effective_configuration=args.to_dict(), dataset_rows=len(scope['dataset']),
            prompt_sha256=sha_text(scope['prompt']), trainable_inventory=[dict(name=name, shape=list(p.shape),
                dtype=str(p.dtype)) for name, p in model.named_parameters() if p.requires_grad])
        trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
        state = {name: value.detach().cpu().contiguous() for name, value in get_peft_model_state_dict(model).items()}
        save_file(state, str(output / 'initial-adapter.safetensors'))
        result['initial_adapter_sha256'] = sha(output / 'initial-adapter.safetensors')
        from functools import wraps
        rewards = []
        reward_parts = {}
        for name in ('function_works', 'no_cheating', 'strategy_succeeds'):
            function = scope[name]
            @wraps(function)
            def recorded(completions, _function=function, **kwargs):
                values = _function(completions, **kwargs)
                reward_parts[_function.__name__] = values
                if _function.__name__ == 'strategy_succeeds':
                    combined = [sum(parts[i] for parts in reward_parts.values()) for i in range(len(values))]
                    row = dict(step=trainer.state.global_step, elapsed_seconds=result['training_seconds'],
                        completions=[item[0]['content'] for item in completions], strategy_reward=values,
                        total_reward=combined, zero_variance_group=len(set(combined)) == 1)
                    with (output / 'rollouts.jsonl').open('a') as stream:
                        stream.write(json.dumps(row, allow_nan=False) + '\n')
                return values
            rewards.append(recorded)
        class Audit(TrainerCallback):
            def on_train_begin(self, args, state, control, **kwargs):
                self.started = None
                self.segment_start = None
                self.prior = plan.get('prior_training_seconds', 0.)
                self.next_snapshot = (int(self.prior // 600) + 1) * 600
                self.step_times = []
                self.resume_control_step = None
                if plan.get('resume_checkpoint'):
                    from safetensors.torch import load_file
                    from resume_state import differences
                    directory = Path(plan['resume_checkpoint'])
                    actual = {key: value.detach().cpu() for key, value in get_peft_model_state_dict(model).items()}
                    errors = dict(adapter=differences(load_file(str(directory / 'adapter_model.safetensors')), actual),
                        optimizer=differences(torch.load(directory / 'optimizer.pt', map_location='cpu', weights_only=False),
                            kwargs['optimizer'].state_dict()),
                        scheduler=differences(torch.load(directory / 'scheduler.pt', map_location='cpu', weights_only=False),
                            kwargs['lr_scheduler'].state_dict()))
                    if plan['arm'] == 'native':
                        reference = load_file(str(directory / 'ref/adapter_model.safetensors'))
                        restored = get_peft_model_state_dict(model, adapter_name='ref')
                        # PEFT promotes frozen BF16 ref tensors to FP32 on load;
                        # their represented values and frozen status must agree.
                        errors['reference_values'] = differences({key: value.float() for key, value in reference.items()},
                            {key: value.detach().cpu().float() for key, value in restored.items()})
                        errors['reference_trainable'] = [name for name, p in model.named_parameters()
                            if '.ref.' in name and p.requires_grad]
                    result['restored_state'] = dict(exact=not any(errors.values()), mismatches=errors)
                    write(output / 'result.json', result)
                    if any(errors.values()):
                        raise ValueError('Fresh restore changed adapter, optimizer or scheduler state')
            def on_step_begin(self, args, state, control, **kwargs):
                self.step_start = time.monotonic()
                if self.started is None and self.prior:
                    self.started = self.segment_start = self.step_start
            def on_pre_optimizer_step(self, args, state, control, **kwargs):
                self.before = {name: p.detach().cpu().clone() for name, p in trainable.items()}
                gradients = [p.grad for p in trainable.values() if p.grad is not None]
                self.grad_norm = sum(float(g.float().square().sum()) for g in gradients) ** .5
                if not gradients or not all(bool(torch.isfinite(g).all()) for g in gradients):
                    raise ValueError('Missing or nonfinite learner gradients')
            def on_step_end(self, args, state, control, **kwargs):
                torch.cuda.synchronize()
                now = time.monotonic()
                delta = sum(float((p.detach().cpu().float() - self.before[name].float()).square().sum())
                            for name, p in trainable.items()) ** .5
                if not all(bool(torch.isfinite(p).all()) for p in trainable.values()):
                    raise ValueError('Nonfinite policy parameters')
                if self.started is None:
                    self.started = self.segment_start = now
                result['training_start_monotonic'] = self.started
                result['prior_training_seconds'] = self.prior
                elapsed = self.prior + now - self.started
                result['training_seconds'] = elapsed
                result['steps'].append(dict(step=state.global_step, elapsed_seconds=elapsed,
                    cycle_seconds=now-self.step_start, gradient_norm=self.grad_norm,
                    parameter_delta_l2=delta, new_gradient_update=self.grad_norm > 0 and delta > 0,
                    learning_rate=kwargs['optimizer'].param_groups[0]['lr']))
                self.step_times.append(now-self.step_start)
                if state.global_step == self.resume_control_step:
                    adapter = {name: value.detach().cpu().contiguous() for name, value in get_peft_model_state_dict(model).items()}
                    save_file(adapter, str(output / f'resume-control-step{state.global_step}.safetensors'))
                due = elapsed >= self.next_snapshot
                finished = (now-self.segment_start >= plan['segment_seconds']
                    or plan.get('pilot_steps', 0) and len(self.step_times) >= plan['pilot_steps'])
                warmup_export = len(self.step_times) == 1 and not self.prior
                if due or finished or warmup_export:
                    # Use Trainer's full model/Adam/scheduler/RNG export, then
                    # close GRPO only at a complete G2/accum2 optimizer boundary.
                    trainer._save_checkpoint(trainer.model, trial=None)
                    checkpoint = output / 'trainer' / ('checkpoint-' + str(state.global_step))
                    result['latest_checkpoint'] = str(checkpoint)
                    result.setdefault('checkpoints', []).append(dict(step=state.global_step,
                        elapsed_seconds=elapsed, requested_boundary=self.next_snapshot,
                        path=str(checkpoint)))
                    if warmup_export:
                        self.resume_control_step = state.global_step+1
                    while elapsed >= self.next_snapshot:
                        self.next_snapshot += 600
                if finished:
                    control.should_training_stop = True
                write(output / 'result.json', result)
            def on_log(self, args, state, control, logs=None, **kwargs):
                result.setdefault('logs', []).append(dict(step=state.global_step,
                    elapsed_seconds=result['training_seconds'], **(logs or {})))
                write(output / 'result.json', result)

        trainer = GRPOTrainer(model=model, processing_class=tokenizer, reward_funcs=rewards,
            args=args, train_dataset=scope['dataset'], callbacks=[Audit()])
        result['effective_configuration'] = trainer.args.to_dict()
        if plan.get('warmup_steps') is not None and trainer.args.get_warmup_steps(plan['max_steps']) != plan['warmup_steps']:
            raise ValueError('Trainer changed the declared warmup schedule')
        result['generation_configuration'] = trainer.generation_config.to_dict()
        tokenizer.save_pretrained(output / 'initial-tokenizer')
        write(output / 'result.json', result)
        if plan['arm'] != 'unsloth':
            from candidate import install
            install(trainer, model, result)
        native_loss = trainer.compute_loss
        captures = []
        def retained_loss(current_model, inputs, *positional, **kwargs):
            if len(captures) < 2 and bool(inputs['advantages'].abs().sum()) and bool(inputs['completion_mask'].sum()):
                index = len(captures)
                torch.save({name: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                    for name, value in inputs.items()}, output / f'learner-input-{index}.pt')
                if index == 0:
                    adapter = {name: value.detach().cpu().contiguous() for name, value in get_peft_model_state_dict(model).items()}
                    save_file(adapter, str(output / 'learner-input-adapter.safetensors'))
                captures.append(index)
            return native_loss(current_model, inputs, *positional, **kwargs)
        trainer.compute_loss = retained_loss
        original_generate = model.generate
        def observed_generate(*positional, **kwargs):
            ids = kwargs.get('input_ids', positional[0] if positional else None)
            import hashlib
            numpy_state = np.random.get_state()
            row = dict(step=trainer.state.global_step,
                cuda_rng_sha256=hashlib.sha256(torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest(),
                cpu_rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                numpy_rng_sha256=hashlib.sha256(numpy_state[1].tobytes()+str(numpy_state[2:]).encode()).hexdigest(),
                input_ids_sha256=hashlib.sha256(ids.detach().cpu().numpy().tobytes()).hexdigest())
            result.setdefault('generation_events', []).append(row)
            started = time.monotonic()
            generated = original_generate(*positional, **kwargs)
            torch.cuda.synchronize()
            row['generation_seconds'] = time.monotonic()-started
            return generated
        model.generate = observed_generate
        if trainer.accelerator.num_processes != 1:
            raise ValueError('The official single-GPU global batch must remain two')
        if plan.get('learner_replay'):
            from replay import replay
            replay(plan, output, trainer, model, result)
            return 0 if result['passed'] else 1
        if plan.get('evaluation_checkpoint'):
            if plan.get('likelihood_audit'):
                from likelihood_audit import audit
                audit(plan, output, model, tokenizer, trainer, result)
                return 0 if result['passed'] else 1
            from evaluate import evaluate
            evaluate(plan, output, model, tokenizer, scope, trainer, result)
            return 0 if result['passed'] else 1
        if plan['arm'] == 'native' and plan.get('resume_checkpoint'):
            from resume_state import restore_default_adapter
            result['explicit_default_adapter_restore'] = restore_default_adapter(model, plan['resume_checkpoint'])
        before = time.monotonic()
        trainer.train(resume_from_checkpoint=plan.get('resume_checkpoint'))
        result['train_call_seconds'] = time.monotonic() - before
        result['effective_configuration'] = trainer.args.to_dict()
        cache = result.get('attention_checkpoint_cache')
        if cache and (cache['cached_output_bytes'] != 0 or cache['cached_forward_calls'] != cache['reused_forward_calls']):
            raise RuntimeError('The learner attention cache did not consume every saved output')
        result['passed'] = bool(result.get('latest_checkpoint')) and bool(result['steps'])
        result['ended_by_wall_clock'] = result['training_seconds'] >= (
            plan.get('prior_training_seconds', 0.) + plan['segment_seconds'])
    except BaseException as error:
        result.update(error=type(error).__name__ + ': ' + str(error), traceback=traceback.format_exc())
    finally:
        bindings = getattr(trainer, '_convergence_owned_bindings', None)
        if bindings is not None:
            try:
                cache = result['attention_checkpoint_cache']
                if result['passed'] and (cache['cached_output_bytes'] or cache['cached_forward_calls'] != cache['reused_forward_calls']):
                    raise RuntimeError('Successful learner left unreplayed attention outputs')
                bindings.close()
                result['owned_bindings_closed'] = True
            except BaseException as error:
                result.update(passed=False, teardown_error=type(error).__name__ + ': ' + str(error),
                    teardown_traceback=traceback.format_exc())
        result['closed'] = True
        write(output / 'result.json', result)
    return 0 if result['passed'] else 1


def scope_targets():
    from protocol import TARGETS
    return TARGETS


def sha_text(text):
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    if plan.get('oracle_capture'):
        for path, digest in plan['checkpoint_sha256'].items():
            if sha(path) != digest:
                raise ValueError('Actual-input oracle capture changed: ' + path)
        from oracle import run as qualify
        raise SystemExit(qualify(Path(plan['oracle_capture']), args.output))
    raise SystemExit(run(plan, args.output))
