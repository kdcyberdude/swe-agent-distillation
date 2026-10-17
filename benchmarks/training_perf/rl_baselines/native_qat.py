"""Complete-cycle GRPO around the retained six-rank Gemma31B QAT factory."""
import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from types import MethodType

from common import COMPLETION, CONTEXT, GROUP, SECONDS, forward_flops, geometry, learner_flops, pack, reward, write

ROOT = Path(os.environ['RL_BASELINE_REPO_ROOT'])


def run(plan, output):
    import ctypes
    import signal
    parent = os.getppid()
    if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent:
        raise RuntimeError('Cannot bind native rank lifetime to its torchrun parent')
    rank = int(os.environ['RANK'])
    os.environ['CUDA_VISIBLE_DEVICES'] = plan['gpu_uuids'][rank]
    os.environ['LOCAL_RANK'] = '0'
    output_root = Path(os.environ.get('RL_BASELINE_OUTPUT_ROOT', '/output'))
    for key, directory in [('TORCHINDUCTOR_CACHE_DIR', 'inductor'), ('TRITON_CACHE_DIR', 'triton'),
                           ('CUDA_CACHE_PATH', 'cuda')]:
        os.environ[key] = str(output_root / 'cache' / ('rank'+str(rank)) / directory)
    cores = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, cores[rank * 4:rank * 4 + 4])
    output.mkdir(parents=True, exist_ok=False)
    result = dict(model=plan['name'], rank=rank, passed=False, closed=False, steps=[], events=[],
                  context=CONTEXT, lora_rank=32, group_size=GROUP, objective='GRPO', beta=0.,
                  quantization='existing QAT W4A16 checkpoint/native factory25',
                  mfu_kind='architecture estimate; not hardware FLOP counters')
    def publish():
        write(output / 'result.json', result)
    restore_attention = restore_concat = restore_cache = restore_k = restore_rotary = restore_host_cache = None
    actor_restores = []
    clear_decode = begin_decode = restore_train_attention = None
    try:
        import torch
        import torch.distributed as dist
        from transformers import AutoTokenizer
        sys.path[:0] = [str(ROOT / 'grpo_workstation_lab/adapters'), str(ROOT / 'benchmarks')]
        import qat_bf16_recomputed_policy_v25 as factory
        import resum_training as original
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        torch.cuda.set_device(0)
        torch.manual_seed(3407)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cudnn.allow_tf32 = False
        dist.init_process_group('nccl', timeout=timedelta(seconds=plan['worker_seconds']))
        result['gpu_uuid'] = str(torch.cuda.get_device_properties(0).uuid)
        import qat_attention
        restore_attention = qat_attention.install(torch, result)
        import qat_cache
        restore_cache = qat_cache.install(torch,result)
        base = Path(plan['model_path'])
        import qat_train_attention
        restore_train_attention = qat_train_attention.install(torch,result,plan.get('qat_gpu_kv',False),
            plan.get('qat_bf16_attention',False))
        if plan.get('qat_cpu_shards'):
            import qat_cpu_shards
            result['qat_GPU_AdamW_gate']=qat_cpu_shards.qualify(torch,'cuda')
        if plan.get('attention_probe_only'):
            result.update(passed=True,diagnostic_attention_probe=True,performance_baseline=False)
            dist.barrier()
            return 0
        policy = factory.make_policy(base)
        actor = factory.make_policy(base) if plan.get('qat_actor_inference') else None
        import qat_host_cache
        import qat_actor_native_marlin_linear_v4 as native_marlin
        restore_host_cache, generation_cache_mode = qat_host_cache.install(native_marlin)
        result['qat_prepared_host_cache_limit_bytes'] = qat_host_cache.PREPARED_BYTES
        result['qat_prepared_host_cache_scope'] = 'generation only; native one-layer learner cache'
        import qat_concat
        restore_concat = qat_concat.install(torch, policy, result)
        import qat_k_proj
        restore_k = qat_k_proj.install(torch,policy,result,output)
        import qat_rotary
        restore_rotary = qat_rotary.install(torch,policy,result)
        policy.text_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        native_forward = policy.forward
        def forward(self, ids, cache=None, generate=False):
            if generate:
                return self.text_model(input_ids=ids, use_cache=True, past_key_values=cache)
            return native_forward(ids)
        policy.forward = MethodType(forward, policy)
        policy, _ = (qat_cpu_shards.initialize(torch,factory,policy,base) if plan.get('qat_cpu_shards')
                     else factory.init_policy(policy, base))
        parameters = [p for p in policy.parameters() if p.requires_grad]
        if len(parameters) != 220 or any(p.shape[-1] != 32 and p.shape[0] != 32 for p in parameters):
            raise ValueError('Original rank32 QAT adapter topology required')
        lora_count = sum(p.numel() for p in parameters)
        optimizer = (qat_cpu_shards.GPUAdamW(torch,parameters) if plan.get('qat_cpu_shards')
                     else torch.optim.AdamW(parameters, lr=1e-5))
        if plan.get('qat_cpu_shards'):
            result['qat_FSDP_shard_placement']='CPUOffloadPolicy(pin_memory=False); GPU single-tensor AdamW mirrors'
        torch.manual_seed(3407 + rank)
        result['rollout_seed'] = 3407 + rank
        tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
        rows = [json.loads(x) for x in Path(plan['dataset_path']).read_text().splitlines() if x]
        packed = [pack(row, tokenizer) for row in rows]
        result['dataset'] = [r[2] for r in packed]
        result['dataset_sha256'] = plan['dataset_sha256']
        shape = geometry(json.loads((base / 'config.json').read_text()))
        eos = set(tokenizer.encode(tokenizer.eos_token, add_special_tokens=False))
        generation_eos = json.loads((base / 'generation_config.json').read_text()).get('eos_token_id', [])
        eos.update([generation_eos] if isinstance(generation_eos, int) else generation_eos)
        original_backend = policy.config._attn_implementation
        if actor is not None:
            import qat_actor
            import qat_decode_cache
            result['qat_actor_state'] = qat_actor.refresh(torch, policy, actor, 'cuda')
            references = qat_actor.k_references(policy)
            actor_restores.append(qat_concat.install(torch, actor, result))
            actor_restores.append(qat_k_proj.install(torch, actor, result, output, references=references))
            actor_restores.append(qat_rotary.install(torch, actor, result))
            if plan.get('qat_async_weights'):
                import qat_async_weights
                actor_restores.append(qat_async_weights.install(torch,native_marlin,actor,result))
            if plan.get('qat_fused_decode'):
                import qat_projection_reuse
                actor_restores.append(qat_projection_reuse.install(torch,native_marlin,actor,result))
            begin_decode, clear_decode, restore_decode = qat_decode_cache.install(torch, native_marlin, result,
                capacity=16*2**30 if plan.get('qat_cpu_shards') else 4*2**30,
                headroom=(3 if plan.get('qat_cpu_shards') else 5)*2**30)
            actor_restores.append(restore_decode)
            actor.config._attn_implementation = 'sdpa'
            policy.config._attn_implementation = 'sdpa'
            policy.eval()
            with torch.no_grad():
                probe = torch.tensor([packed[rank % len(packed)][1][:128]], device=0)
                native_states = policy(probe, generate=True)
                actor_states = actor.text_model(input_ids=probe, use_cache=True)
                a, b = native_states.last_hidden_state, actor_states.last_hidden_state
                exact = torch.equal(a, b)
                result['qat_actor_representation_gate'] = dict(passed=exact,represented_outputs_exact=exact,
                    tokens=128,relative_l2=float((a.float()-b.float()).norm()/a.float().norm()),
                    dense_frozen_base_gathers_removed=True,learner_unchanged=True)
                torch.save(dict(input_ids=probe.cpu(),native=a.cpu(),actor=b.cpu()),output/'actor-represented-gate.pt')
                if plan.get('qat_fused_decode'):
                    native_decode = policy(probe[:,-1:],cache=native_states.past_key_values,generate=True)
                    actor_decode = actor.text_model(input_ids=probe[:,-1:],use_cache=True,
                        past_key_values=actor_states.past_key_values)
                    exact_decode = torch.equal(native_decode.last_hidden_state,actor_decode.last_hidden_state)
                    result['qat_fused_decode_gate'] = dict(passed=exact_decode,represented_outputs_exact=exact_decode,
                        cached_prefix_tokens=128,decode_tokens=1,original_learner_unchanged=True)
                    torch.save(dict(input_ids=probe[:,-1:].cpu(),native=native_decode.last_hidden_state.cpu(),
                        actor=actor_decode.last_hidden_state.cpu()),output/'fused-decode-represented-gate.pt')
                    del native_decode,actor_decode
                    if not exact_decode:
                        raise ValueError('Fused decode reuse changed native represented outputs')
                del native_states, actor_states, a, b, probe
                if not exact:
                    raise ValueError('Native packed inference replica changed represented output')
            prepared_path = output/'native-prepared-weights.pt'
            prepared_hashes = qat_host_cache.snapshot(torch, native_marlin, prepared_path)
            result['qat_prepared_cpu_snapshot'] = dict(path=str(prepared_path),bytes=qat_host_cache.PREPARED_BYTES,
                tensors_bit_hash_checked_on_reload=True)
            generation_cache_mode(False)
            policy.config._attn_implementation = original_backend
            torch.cuda.empty_cache()
        publish()
        for step in range(100000):
            start = time.monotonic()
            example, prompt, audit = packed[(step + rank) % len(packed)]
            trajectories, rewards = [], []
            if actor is not None and step > 0:
                result['qat_actor_state'] = qat_actor.refresh(torch, policy, actor, 'cuda')
            if actor is not None and plan.get('qat_gpu_kv'):
                torch.cuda.empty_cache()
                torch._C._accelerator_setAllocatorSettings('expandable_segments:False')
            generation_cache_mode(True)
            if actor is not None:
                qat_host_cache.reload(torch, native_marlin, prepared_path, prepared_hashes)
            policy.eval()
            policy.config._attn_implementation = 'sdpa'
            with torch.no_grad():
                for attempt in range(0 if plan.get('replay_groups') else GROUP):
                    if clear_decode:
                        clear_decode()
                        native_marlin.clear_native_marlin_gpu_cache()
                        torch.cuda.empty_cache()
                    generated, old_logprobs, cache, finished = [], [], None, False
                    input_ids = torch.tensor([prompt], device=0)
                    phase_start = time.monotonic()
                    for token_step in range(COMPLETION):
                        if token_step in (0, 1, 2, 4, 8, 16, 32) or token_step % 64 == 0:
                            result['generation_progress'] = dict(step=step+1, attempt=attempt+1,
                                sampled_steps=token_step, input_tokens=input_ids.shape[-1],
                                useful_generated_tokens=len(generated), locally_finished=finished,
                                monotonic_seconds=time.monotonic(),
                                cuda_allocated_bytes=torch.cuda.memory_allocated(),
                                cuda_reserved_bytes=torch.cuda.memory_reserved(),
                                native_weight_cache=native_marlin.cache_readout())
                            publish()
                        states = (actor.text_model(input_ids=input_ids,use_cache=True,past_key_values=cache)
                                  if actor is not None else policy(input_ids, cache=cache, generate=True))
                        cache = states.past_key_values
                        head = actor.lm_head if actor is not None else policy.lm_head
                        logits = head(states.last_hidden_state[:, -1:]).float().squeeze(1)
                        softcap = policy.config.final_logit_softcapping
                        logits = torch.tanh(logits / softcap) * softcap
                        logprobs = torch.log_softmax(logits, dim=-1)
                        token = torch.multinomial(logprobs.exp(), 1)
                        if not finished:
                            chosen = int(token)
                            generated.append(chosen)
                            old_logprobs.append(float(logprobs[0, chosen]))
                            finished = chosen in eos
                        # The prefill output contains every prompt hidden state.
                        # Retire it before evaluating the next single token.
                        del states, logits, logprobs
                        if token_step == 0:
                            # FSDP communication and activation allocations use
                            # different streams. Return unused long-prefill
                            # reservations before the next tiny decode call.
                            native_marlin.clear_native_marlin_gpu_cache()
                            torch.cuda.empty_cache()
                            if begin_decode:
                                begin_decode()
                        if actor is None:
                            active = torch.tensor(0 if finished else 1, device=0)
                            dist.all_reduce(active, op=dist.ReduceOp.SUM)
                        input_ids = token
                        if (actor is not None and finished) or (actor is None and int(active) == 0):
                            break
                    del cache
                    torch.cuda.synchronize()
                    text = tokenizer.decode(generated, skip_special_tokens=True)
                    value = reward([text], [example['answer']])[0]
                    rewards.append(value)
                    trajectories.append((generated, old_logprobs, text))
                    flop = forward_flops(shape, len(prompt), head_tokens=1)
                    if len(generated) > 1:
                        flop += forward_flops(shape, len(generated)-1, prefix=len(prompt))
                    result['events'].append(dict(phase='generation', start=phase_start, end=time.monotonic(),
                        prompt_tokens=len(prompt), completion_tokens=len(generated), useful_flops_estimate=flop,
                        padding_work_credited=False))
                    publish()
            if plan.get('replay_groups'):
                retained = json.loads(Path(plan['replay_groups'][rank]).read_text())
                if retained['prompt_ids'] != prompt or retained['dataset_sha256'] != plan['dataset_sha256']:
                    raise ValueError('Retained initial learner group differs from pinned dataset')
                rewards = retained['rewards']
                trajectories = [(c['ids'],c['old_logprobs'],c['text']) for c in retained['completions']]
                result['diagnostic_replay'] = dict(source=plan['replay_groups'][rank],
                    original_rewards_and_behavior_logprobs=True,initial_adapter_seed=7,
                    performance_baseline=False)
            write(output / ('retained-group-' + str(step) + '.json'), dict(prompt_ids=prompt,
                answer=example['answer'], completions=[dict(ids=g,old_logprobs=o,text=t)
                for g,o,t in trajectories],rewards=rewards,initial_or_current_step=step,
                dataset_sha256=plan['dataset_sha256']))
            if clear_decode:
                clear_decode()
                dist.barrier()
            generation_cache_mode(False)
            torch.cuda.empty_cache()
            if actor is not None and plan.get('qat_gpu_kv'):
                torch._C._accelerator_setAllocatorSettings('expandable_segments:True')
                result['qat_allocator_phases']='standard decode; expandable learner allocations'
            policy.config._attn_implementation = original_backend
            policy.train()
            optimizer.zero_grad(set_to_none=True)
            values = torch.tensor(rewards, dtype=torch.float32, device=0)
            advantages = (values-values.mean()) / (values.std() + 1e-4)
            before = [p.detach().to_local().float().cpu().clone() if hasattr(p, 'to_local')
                      else p.detach().float().cpu().clone() for p in parameters]
            for (generated, old, text), advantage in zip(trajectories, advantages, strict=True):
                phase_start = time.monotonic()
                result['learner_progress'] = dict(step=step+1,stage='forward',
                    monotonic_seconds=phase_start,cuda_allocated_bytes=torch.cuda.memory_allocated(),
                    cuda_reserved_bytes=torch.cuda.memory_reserved())
                publish()
                ids = torch.tensor(prompt + generated, device=0)
                positions = torch.arange(len(prompt), len(ids), device=0)
                # The retained factory already owns its recompute schedule;
                # store outer activations on CPU to fit the24GB ranks.
                with qat_train_attention.cpu_saved_tensors(torch):
                    hidden = policy(ids.unsqueeze(0)).squeeze(0)
                    result['learner_progress'].update(stage='logprob',monotonic_seconds=time.monotonic())
                    publish()
                    new = original.selected_logprobs(hidden, policy.lm_head, ids, positions,
                        chunk_size=16, softcap=policy.config.final_logit_softcapping)
                    old = torch.tensor(old, device=0)
                    loss = original.clipped_grpo_loss(new, old, float(advantage), clip_epsilon=.2) / (GROUP * len(generated))
                    result['learner_progress'].update(stage='backward',monotonic_seconds=time.monotonic())
                    publish()
                    loss.backward()
                torch.cuda.synchronize()
                result['events'].append(dict(phase='learner', start=phase_start, end=time.monotonic(),
                    prompt_tokens=len(prompt), completion_tokens=len(generated),
                    useful_flops_estimate=learner_flops(shape, len(prompt), len(generated), lora_count),
                    advantage_nonzero=float(advantage) != 0))
            local_gradients = [p.grad.to_local() if hasattr(p.grad, 'to_local') else p.grad
                               for p in parameters if p.grad is not None]
            if not local_gradients or any(not bool(torch.isfinite(g).all()) for g in local_gradients):
                raise ValueError('Absent or nonfinite QAT learner gradients')
            norm = sum(float(g.float().square().sum()) for g in local_gradients) ** .5
            if not plan.get('qat_cpu_shards'):
                torch.nn.utils.clip_grad_norm_(parameters, 1.)
            optimizer.step()
            local_parameters = [p.detach().to_local() if hasattr(p, 'to_local') else p.detach() for p in parameters]
            delta = sum(float((p.float().cpu()-b).square().sum()) for p, b in zip(local_parameters, before, strict=True)) ** .5
            del before
            if not math.isfinite(norm) or not math.isfinite(delta):
                raise ValueError('Nonfinite QAT gradient norm or post-optimizer parameter delta')
            result['steps'].append(dict(step=step+1, start=start, end=time.monotonic(), gradient_norm=norm,
                parameter_delta_l2=delta, useful_update=delta > 0 and norm > 0, rewards=rewards,
                zero_variance_group=bool(values.std() == 0), learning_rate=1e-5))
            write(output / ('rollout-' + str(step) + '.json'), dict(prompt_ids=prompt, answer=example['answer'],
                completions=[dict(ids=g, old_logprobs=o, text=t) for g, o, t in trajectories], rewards=rewards))
            if step == 0:
                dist.barrier()
                if plan.get('replay_groups'):
                    result['passed'] = True
                    break
                if rank == 0:
                    write(output_root / 'measurement-request.json', dict(seconds=SECONDS))
                until = time.monotonic() + 45
                while not (output_root / 'measurement-ready.json').exists():
                    if time.monotonic() > until:
                        raise TimeoutError('Six-device counters not ready')
                    time.sleep(.1)
                ready = json.loads((output_root / 'measurement-ready.json').read_text())
                if not ready['all_six_ready']:
                    raise ValueError(ready)
                dist.barrier()
                begin = torch.tensor(time.monotonic() if rank == 0 else 0., dtype=torch.float64, device=0)
                dist.broadcast(begin, 0)
                result.update(measurement_start=float(begin), measurement_end=float(begin)+SECONDS)
            publish()
            if step > 0 and time.monotonic() >= result['measurement_end']:
                result['complete_cycle_900_qualified'] = any(result['measurement_start'] <= s['start'] and
                    s['end'] <= result['measurement_end'] for s in result['steps'][1:])
                result['passed'] = True
                break
        torch.save({n: (p.detach().to_local() if hasattr(p, 'to_local') else p.detach()).cpu()
                    for n, p in policy.named_parameters() if p.requires_grad}, output / 'final_adapter_shard.pt')
        torch.save(optimizer.state_dict(), output / 'optimizer.pt')
    except BaseException as error:
        result.update(passed=False,error=type(error).__name__ + ': ' + str(error), traceback=traceback.format_exc())
    finally:
        for restore_actor in reversed(actor_restores):
            restore_actor()
        if restore_train_attention:
            restore_train_attention()
        if restore_rotary:
            restore_rotary()
        if restore_k:
            restore_k()
        if restore_cache:
            restore_cache()
        if restore_concat:
            restore_concat()
        if restore_attention:
            restore_attention()
        if restore_host_cache:
            restore_host_cache()
        result['closed'] = True
        publish()
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(run(json.loads(args.plan.read_text()), args.output / ('rank' + os.environ['RANK'])))
