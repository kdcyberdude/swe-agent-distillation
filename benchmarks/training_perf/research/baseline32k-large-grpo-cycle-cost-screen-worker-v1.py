"""Default-off canonical first K6 segment timing diagnostic; no optimizer."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
from types import FunctionType, SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ENTRY = Path(__file__).resolve()
PREP = HERE / 'baseline32k-large-grpo-cycle-cost-screen-PREP-v1.json'
AP = HERE / 'baseline32k-large-grpo-cycle-cost-screen-admitted-v1.json'


def load(path, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


original = load(HERE / 'baseline32k-large-grpo-cycle-worker-v4.py', 'held_native_learner4')
require = original.require


def operation():
    return dict(recipe='large_grpo_original_first_segment_cost_screen', context_cap=32768,
        combined_cap=True, layers=list(range(60)), rank=32, alpha=64, world_size=6,
        population_std_K6=True, mean_nonempty_compaction_intervals=True,
        clip_epsilon=.2, KL_coefficient=0., selected_logprob_chunk=128,
        native_BF16_softcap_then_FP32_logsoftmax=True, activation_storage='gpu',
        allocator='default', selector='original_flat_segment_index_0', real_owner_rank=0,
        native_T2_padding_ranks=[1, 2, 3, 4, 5], genuine_Adam=False, optimizer_steps=0,
        complete_cycles=0, all_action_parity_qualification=False,
        full_group_gradient_qualification=False, MFU_qualification=False,
        selected_call_parity_limits=dict(mean_abs=.02, maximum_abs=.10),
        gradient_reduction='one direct GPU AVG of the diagnostic partial gradient')


def validate_plan(prep, plan):
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
        and plan['default_off'] is False and plan['dispatch_allowed'] is True
        and set(plan) == set(prep) | {'root_admission'}
        and all(plan[k] == v for k, v in prep.items() if k not in ('default_off', 'dispatch_allowed')),
        'Exact root protected source/input/objective/shape/cost diagnostic packet')
    review = plan['root_admission']
    import uuid
    require(set(review) == {'review', 'attempt_id', 'admitted'} and review['admitted'] is True
        and uuid.UUID(hex=review['attempt_id']).hex == review['attempt_id'], 'Fresh diagnostic root admission')
    require(plan['operation'] == operation() and plan['actual_closed_K6_inputs_present'] is True
        and plan['actual_original_six_seeds'] == [2026092900 + i for i in range(6)]
        and plan['original_update']['maximum_segment_tokens'] == 32768
        and plan['original_update']['policy_version'] == 'base'
        and plan['original_update']['resume'] is None
        and plan['original_update']['learning_rate'] == 1e-5
        and plan['original_update']['backward_only'] is True
        and plan['original_update']['preflight'] is False,
        'Complete original base K6, native first segment and no optimizer substitution')
    cost = plan['cost']
    require(plan['timeout_seconds'] == 900
        and cost['worker_seconds'] == 830 and cost['controller_seconds'] == 880
        and cost['queue_seconds'] == 900 and cost['cpu_threads'] == 26
        and cost['host_max_ram_gib'] == 160 and cost['total_with_observers_max_ram_gib'] == 168
        and cost['allocator_bytes'] == {str(i): 22 * 2**30 for i in range(6)},
        'Exact bounded six-GPU diagnostic resource allocation')
    return plan


capacity_namespace = dict(vars(original._capacity), ENTRY=ENTRY, PREP=PREP, AP=AP,
                          validate_plan=validate_plan)
for name, value in vars(original._capacity).items():
    if isinstance(value, FunctionType) and value.__globals__ is vars(original._capacity):
        bound = FunctionType(value.__code__, capacity_namespace, value.__name__,
                             value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        capacity_namespace[name] = bound
capacity_namespace['validate_plan'] = validate_plan
capacity = SimpleNamespace(**capacity_namespace)
read, write, sha = capacity.read, capacity.write, capacity.sha
admission, queue_sources, rank_leases = capacity.admission, capacity.queue_sources, capacity.rank_leases


def canonical_first(namespace, rollouts, advantages, rank):
    schedule = namespace['serialized_segment_schedule'](rollouts, advantages, rank=rank, world_size=6)
    require(len(schedule) == namespace['_GROUP']['calls'], 'Original complete schedule remains dense')
    row = list.__getitem__(schedule, 0)
    first = rollouts[0].segments[0]
    rollout, segment, advantage, real = row
    require(rollout is rollouts[0] and real is (rank == 0), 'Canonical first row and original owner')
    if real:
        require(segment is first and advantage == advantages[(rollout.task_id, rollout.rollout_id)],
                'Full original first call and complete-K6 advantage')
    else:
        require(segment.input_ids == first.input_ids[:2] and segment.action_mask == (False, True)
            and segment.old_logprobs == (None, 0.) and advantage == 0.
            and segment.resum_segment_index == first.resum_segment_index, 'Original T2 zero-loss padding')
    return row, dict(schedule.descriptions[0])


def scoped_parity(namespace, policy, segment, real, device, execution):
    """Selected-call evidence only. The original full-group audit is untouched."""
    torch, dist, resum = namespace['torch'], namespace['dist'], namespace['old'].resum
    was_training = policy.training
    policy.eval()
    try:
        with torch.no_grad():
            ids = torch.tensor(segment.input_ids, dtype=torch.long, device=device)
            positions = torch.tensor([i for i, x in enumerate(segment.action_mask) if x], device=device)
            with execution(policy):
                hidden = policy(ids.unsqueeze(0)).squeeze(0)
            scores = resum.selected_logprobs(hidden, policy.lm_head, ids, positions,
                chunk_size=128, softcap=policy.config.final_logit_softcapping).float()
            behavior = torch.tensor([segment.old_logprobs[i] for i in positions.tolist()],
                                    dtype=torch.float32, device=device)
            guard = (torch.isfinite(scores).all() & torch.isfinite(behavior).all()).to(dtype=torch.int32)
            dist.all_reduce(guard, op=dist.ReduceOp.MIN)
            require(bool(guard.item()), 'Finite actual selected-call scores on all six ranks')
            delta = (scores - behavior).abs().double()
            evidence = dict(real_segment=real, actions=len(positions),
                mean_abs_error=float(delta.mean()) if real else None,
                max_abs_error=float(delta.max()) if real else None,
                current_logprobs=scores.cpu().tolist() if real else [],
                behavior_logprobs=behavior.cpu().tolist() if real else [],
                positions=positions.cpu().tolist() if real else [])
            passed = not real or (evidence['mean_abs_error'] <= .02 and evidence['max_abs_error'] <= .10)
            decision = torch.tensor(int(passed), dtype=torch.int32, device=device)
            dist.all_reduce(decision, op=dist.ReduceOp.MIN)
            require(bool(decision.item()), 'Selected-call parity failed original mean .02 / max .10 limits')
            return dict(**evidence, mean_limit=.02, max_limit=.10, selected_call_parity_passed=passed,
                original_all_action_audit_passed=None, scope='canonical first call only; no full-group qualification')
    finally:
        policy.train(was_training)


def screen(learner, args, plan, output, runtime_factory, modules):
    namespace = learner.update.__globals__
    torch, dist, old = namespace['torch'], namespace['dist'], namespace['old']
    require(args.base.resolve() == namespace['BASE'].resolve(), 'Original QAT checkpoint only')
    learner.configure_policy_factory(args.policy_factory)
    namespace['verify_preparation'](args.rollouts, args.provenance, args.base_sha256)
    rollouts = namespace['validate_rollouts'](args.rollouts, args.policy_version,
                                            args.base_sha256, args.maximum_segment_tokens)
    require(len(rollouts) == 6 and rollouts[0].task_id == 'requests_7505', 'Original canonical TRAIN8 complete K6')
    proof = namespace['_PREPARATION']
    group = namespace['checked_link'](proof['complete_group_binding'])
    require([episode['seed'] for episode in group['episodes']] == plan['actual_original_six_seeds'],
            'All original independently reset seeds, no outcome selection')
    advantages = old.resum.rollout_advantages(rollouts)
    require(any(advantages.values()), 'Original zero-variance group cannot supply this diagnostic')
    rank = int(namespace['os'].environ['LOCAL_RANK'])
    identity = old.verify_rank_device_identity(rank)
    torch.cuda.set_device(rank)
    checkpoint = plan['checkpoint_identity']
    path = Path(checkpoint['path'])
    full = read(Path(checkpoint['actual_current_full_content_receipt']['path']))
    require(path.resolve() == (args.base / 'model.safetensors').resolve()
        == Path(full['model_path']).resolve(), 'Full-content proof belongs to this exact original checkpoint')
    require(sha(checkpoint['actual_current_full_content_receipt']['path'])
        == checkpoint['actual_current_full_content_receipt']['sha256']
        and full['status'] == 'pass' and full['sha256'] == args.base_sha256
        and full['stable_identity'] is True, 'Retained original full-byte checkpoint identity')
    stat = path.stat()
    require(dict(device=stat.st_dev, inode=stat.st_ino, size=stat.st_size,
        mtime_ns=stat.st_mtime_ns, ctime_ns=stat.st_ctime_ns) == full['after_stat'],
        'Checkpoint identity has stayed unchanged since its earned full-content proof')
    dist.init_process_group('nccl')
    try:
        require(dist.get_world_size() == 6 and dist.get_rank() == rank, 'Original six-rank learner group')
        policy = runtime_factory.make_policy(args.base)
        policy.text_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        policy, _ = runtime_factory.init_policy(policy, args.base)
        device = torch.device('cuda', rank)
        before = namespace['adapter_checksum'](old.resum.adapter_state(policy))
        base_before = old.frozen_base_fingerprints(policy)
        row, description = canonical_first(namespace, rollouts, advantages, rank)
        rollout, segment, advantage, real = row
        previous = modules.resident._active
        timings = {}
        try:
            modules.resident._active = dict(description, phase='diagnostic_first_call_parity')
            torch.cuda.synchronize(device)
            began = namespace['time'].monotonic()
            parity = scoped_parity(namespace, policy, segment, real, device, runtime_factory.execution)
            torch.cuda.synchronize(device)
            timings['selected_call_parity_seconds'] = namespace['time'].monotonic() - began
            policy.zero_grad(set_to_none=True)
            modules.resident._active = dict(description, phase='diagnostic_first_call_partial_gradient')
            runtime_factory.guard(policy)
            with runtime_factory.execution(policy):
                torch.cuda.synchronize(device)
                began = namespace['time'].monotonic()
                loss = namespace['paper_segment_loss'](policy, rollout, segment, advantage, device)
                torch.cuda.synchronize(device)
                timings['paper_surrogate_forward_seconds'] = namespace['time'].monotonic() - began
                old.resum._train_collective_finite_loss(loss, device)
                scalar = loss.detach().item()
                began = namespace['time'].monotonic()
                (loss * dist.get_world_size()).backward()
                torch.cuda.synchronize(device)
                timings['paper_surrogate_backward_seconds'] = namespace['time'].monotonic() - began
            began = namespace['time'].monotonic()
            reduction = runtime_factory.gradient_mean_allreduce(policy)
            torch.cuda.synchronize(device)
            timings['partial_gradient_AVG_seconds'] = namespace['time'].monotonic() - began
        finally:
            modules.resident._active = previous
        rows = modules.scheduler.trainable_rows(policy, torch)
        finite = torch.tensor(int(len(rows) == 220 and all(p.grad is not None for _, p, _ in rows)), device=device)
        square = torch.zeros((), dtype=torch.float32, device=device)
        for _, parameter, _ in rows:
            if parameter.grad is not None:
                finite *= int(torch.isfinite(parameter.grad).all())
                if rank == 0:
                    square.add_(parameter.grad.float().square().sum())
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        norm = square.sqrt()
        dist.broadcast(norm, src=0)
        require(bool(finite.item()) and bool(torch.isfinite(norm)) and float(norm) > 0,
                'All220 finite nonzero mean-reduced diagnostic partial gradients')
        require(namespace['adapter_checksum'](old.resum.adapter_state(policy)) == before
            and old.frozen_base_fingerprints(policy) == base_before, 'No optimizer or frozen-base change')
        write(output / f'rank{rank}.screen.json', dict(rank=rank, identity=identity,
            selection=description, complete_K6_calls=namespace['_GROUP']['calls'],
            complete_K6_actions=namespace['_GROUP']['actions'],
            original_interval_count=namespace['_GROUP']['interval_count'],
            original_interval_action_count=namespace['_GROUP']['denominators'][
                (rollout.task_id, rollout.rollout_id, segment.resum_segment_index)],
            complete_K6_advantages={r.rollout_id: advantages[(r.task_id, r.rollout_id)] for r in rollouts},
            actual_advantage=advantage, selected_call_parity=parity, timings=timings,
            actual_paper_loss=scalar, partial_mean_gradient_norm_FP32=float(norm), gradient_reduction=reduction,
            adapter_unchanged=True, optimizer_steps=0, complete_cycles=0, MFU=None,
            full_group_gradient_qualification=False, original_all_action_audit_passed=None,
            numerical_qualified=False, pilot_training_quality_qualified=False, broader_quality_qualified=False,
            scope='Original canonical first segment and native padding only; complete K6 normalization, no Adam'))
    finally:
        namespace['dist'].destroy_process_group()


def run_source():
    source = inspect.getsource(original.run)
    before = '        learner.update(SimpleNamespace(**arguments))'
    after = '        screen(learner, SimpleNamespace(**arguments), plan, output, runtime_factory, modules)'
    require(source.count(before) == 1, 'Exactly one original learner invocation seam')
    result = source.replace(before, after)
    result = result.replace('            learner_elapsed_seconds=time.monotonic()-began,',
        "            learner_elapsed_seconds=time.monotonic()-began, diagnostic=read(output / f'rank{rank}.screen.json'),")
    scope = 'Original complete-K6 real learner update/export/reload stage only. Parent must join fresh collection, actual phase counters and restore/handoff evidence before a complete-cycle claim.'
    diagnostic_scope = 'Canonical first-segment cost diagnostic only; original complete K6 normalization, no Adam or all-action/full-gradient/cycle qualification.'
    result = result.replace(scope, diagnostic_scope)
    require(result.replace(after, before).replace(
        "            learner_elapsed_seconds=time.monotonic()-began, diagnostic=read(output / f'rank{rank}.screen.json'),",
        '            learner_elapsed_seconds=time.monotonic()-began,').replace(diagnostic_scope, scope) == source,
        'Original native worker inverse outside diagnostic invocation and receipt metadata')
    return result


namespace = dict(vars(original), ENTRY=ENTRY, PREP=PREP, AP=AP, capacity=capacity,
    admission=admission, rank_leases=rank_leases, queue_sources=queue_sources, screen=screen)
exec(compile(run_source(), str(ENTRY) + ':native_worker4_diagnostic_seam', 'exec'), namespace)
run = namespace['run']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"GPU_framework_calls":0,"optimizer_steps":0,"complete_cycles":0}')
        return
    require(args.output is not None, 'Actual root-owned diagnostic output')
    run(admission(args.plan), args.output.resolve())


if __name__ == '__main__':
    main()
