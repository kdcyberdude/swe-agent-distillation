"""One isolated BASE full144 update/export; candidate compares before its sole step."""
from BASE_cache_matched_cycle_common_v1 import *


def initial_state(path, manifest, policy, optimizer, device, rank, inputs, output, arm):
    import torch
    initial = learner.adapter_checksum(learner.old.resum.adapter_state(policy))
    empty = state_summary(optimizer.state_dict())
    require(not optimizer.state and empty['tensor_count'] == 0, 'Fresh initial AdamW must be empty')
    initial_directory = output / 'initial_state'
    if rank == 0: initial_directory.mkdir(mode=0o700)
    __import__('torch.distributed', fromlist=['barrier']).barrier()
    if arm == 'whole_cpu_cache_short_local_head8':
        baseline = phase_record(path, manifest, 'baseline', 'update', rank)
        saved = baseline['initial_state']
        require(initial == saved['adapter_sha256'] and empty == saved['optimizer_state'],
            'Independent BASE seed7 reconstructions differ before copying initial state')
        prior = Path(manifest['resource_request']['artifact_root']) / 'baseline/update/initial_state'
        for name, digest in saved['rank_state_sha256'].items():
            require(controls.digest(prior / f'{name}-rank{rank}.pt') == digest, 'Observed baseline initial state changed')
        optimizer.load_state_dict(torch.load(prior / f'optimizer-rank{rank}.pt', map_location=device, weights_only=True))
        rng = torch.load(prior / f'rng-rank{rank}.pt', map_location='cpu', weights_only=True)
        torch.set_rng_state(rng['cpu']); torch.cuda.set_rng_state(rng['cuda'], device)
        require(state_summary(optimizer.state_dict()) == empty and rng_summary(device) == saved['CPU_CUDA_RNG'],
            'Candidate copied baseline empty AdamW/RNG must be exact')
        inputs['_baseline_prepared_buffers'] = baseline['backward']['cache_profile']['prepared_buffers']
        inputs['_baseline_selected_outputs'] = baseline['backward']['actual_learner_selected_forward_outputs']
    hashes = learner.save_rank_state(optimizer, initial_directory, rank, device)
    result = {'adapter_sha256': initial, 'optimizer_state': empty, 'CPU_CUDA_RNG': rng_summary(device),
        'rank_state_sha256': hashes, 'independent_fresh_seed7_initialization': True,
        'historical_training_before_adapter_checksum': 'UNOBSERVED',
        'baseline_initial_state_copy_verified': arm == 'whole_cpu_cache_short_local_head8'}
    atomic_new_json(output / f'initial-rank{rank}.json', result)
    return result


def compare_before_step(path, manifest, arm, rank, result, gradients, device, output):
    import torch
    import torch.distributed as dist
    if arm == 'baseline': return None
    baseline = phase_record(path, manifest, 'baseline', 'update', rank)
    left = baseline['diagnostic_gradients']
    require(controls.digest(left['path']) == left['sha256'], 'Observed original full144 named gradients changed')
    comparison = compare_gradients(left, gradients, device)
    same = result['losses'] == baseline['backward']['losses'] and result['grad_norm'] == baseline['backward']['grad_norm']
    same &= result['all240_packed_buffers_match_baseline'] and result['all_original_call_selected_forward_outputs_exact_equal']
    gate = torch.tensor(int(same), device=device); dist.all_reduce(gate, op=dist.ReduceOp.MIN)
    raw = {**comparison, 'all6_original_losses_norm_forward_and240_buffers_exact': bool(gate.item()),
        'candidate_optimizer_steps_at_comparison': learner._OPTIMIZER_STEPS}
    atomic_new_json(output / f'comparison-before-step-rank{rank}.json', raw)
    require(comparison['all_six_ranks_exact_equal'] and gate.item()
        and learner._OPTIMIZER_STEPS == 0,
        'Candidate full144 mismatch preserved; its optimizer step is refused')
    return raw


def clip_and_step(policy, optimizer, norm):
    require(math.isfinite(norm) and norm > 0, 'Original finite nonzero full gradient norm required')
    gradients = [parameter.grad for parameter in policy.parameters() if parameter.requires_grad]
    scale = min(1., 1. / (norm + 1e-6))
    for gradient in gradients: gradient.mul_(scale)
    learner.guarded_optimizer_step(policy, optimizer)
    require(learner._OPTIMIZER_STEPS == 1, 'Exactly one original guarded AdamW update required')
    return scale


def run(path, arm):
    import torch
    import torch.distributed as dist
    started = time.monotonic()
    manifest, metadata, inputs, artifact, rank, identity = owned_start(path)
    output = artifact / arm / 'update'
    require(output.is_dir(), 'Coordinator must create exact fresh phase directory before child startup')
    row = evidence(path, manifest, rank, identity, arm, 'update')
    atomic_new_json(output / f'rank_{rank}_started.json', {**row, 'optimizer_steps': 0})
    try:
        immutable = frozen.immutable_inputs(manifest)
        with benchmark.factory25_scope():
            policy, optimizer, device, empty = frozen.load_initial_BASE(manifest, metadata, rank, inputs)
            initial = initial_state(path, manifest, policy, optimizer, device, rank, inputs, output, arm)
            loaded = time.monotonic()
            base_before = learner.old.frozen_base_fingerprints(policy)
            torch.cuda.reset_peak_memory_stats(device); torch.cuda.synchronize(device); dist.barrier()
            branch_started = time.monotonic()
            result = benchmark.run_branch(policy, optimizer, inputs, device,
                output / 'original_native_audit', manifest['source_sha256'], arm)
            torch.cuda.synchronize(device); dist.barrier()
            closed = require_cache_closed(policy)
            require(state_summary(optimizer.state_dict()) == empty and rng_summary(device) == initial['CPU_CUDA_RNG'],
                'Native audit/full144 backward must preserve copied initial AdamW and CPU/CUDA RNG')
            require(result['training_macro_rounds'] == 24 and result['real_call_forwards'] == 24
                and result['complete_group_backward'] is True and result['original_native_objective_loss_exact'] is True,
                'Every original real call/24round/full native objective required')
            gradients = save_gradients(policy, optimizer, output, rank, result)
            comparison = compare_before_step(path, manifest, arm, rank, result, gradients, device, output)
            atomic_new_json(output / f'backward-rank{rank}.json', {**row, 'backward': result,
                'diagnostic_gradients': gradients, 'comparison_before_step': comparison,
                'optimizer_steps': 0, 'cache_closed_before_step': closed})
            backward_finished = time.monotonic()
            scale = clip_and_step(policy, optimizer, result['grad_norm'])
            learner.old.assert_frozen_base(policy)
            require(learner.old.frozen_base_fingerprints(policy) == base_before, 'Frozen base changed during sole step')
            stepped = time.monotonic()
            stage = artifact / arm / 'updated.partial'
            checksum = learner.save_adapter(policy, stage, learner.BASE)
            require(checksum != initial['adapter_sha256'], 'Sole update must change actual BF16 adapter bytes')
            optimizer.zero_grad(set_to_none=True)
            learner.old.resum._prepare_adapter_reload(optimizer, device)
            require(learner.old.resum.verify_adapter_reload(policy, stage, rank=rank),
                'Original export/reload changed adapter output')
            state = state_summary(optimizer.state_dict())
            require(state['tensor_count'] > 0 and state['optimizer_step_values']
                and set(state['optimizer_step_values']) == {1.}, 'All original AdamW tensor states require sole step1')
            post_rng = rng_summary(device)
            hashes = learner.save_rank_state(optimizer, stage, rank, device)
            gathered = [None] * 6; dist.all_gather_object(gathered, hashes)
            if rank == 0:
                atomic_new_json(stage / 'diagnostic_state.json', diagnostic_metadata(manifest, arm, checksum,
                    initial['adapter_sha256'], gathered))
            atomic_new_json(output / f'rank_{rank}_result.json', {**row, 'status': 'diagnostic_update_export_reload_complete',
                'optimizer_steps': 1, 'adapter_sha256': checksum, 'initial_state': initial,
                'optimizer_state': state, 'CPU_CUDA_RNG': post_rng, 'rank_state_sha256': hashes,
                'backward': result, 'diagnostic_gradients': gradients, 'comparison_before_step': comparison,
                'cache_closed_before_step': closed, 'clip_scale': scale, 'export_reload_exact': True,
                'frozen_base_sentinels_unchanged': True, 'initial_AdamW_and_RNG_unchanged_through_backward': True,
                'phase_seconds': {'startup_preflight_model_init_initial_state_IO': loaded - started,
                    'full_native_audit_backward_cache_release_gradient_IO_comparison': backward_finished - branch_started,
                    'clip_sole_step_frozen_checks': stepped - backward_finished,
                    'export_reload_state_IO': time.monotonic() - stepped},
                'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(device)})
            dist.barrier()
            if rank == 0: os.replace(stage, artifact / arm / 'updated')
            dist.barrier()
        require(immutable == frozen.immutable_inputs(manifest), 'Captured original input/proof files changed')
        print(json.dumps({'event': 'diagnostic_update_complete', 'rank': rank, 'arm': arm, 'optimizer_steps': 1}), flush=True)
    except Exception:
        atomic_new_json(output / f'rank_{rank}_failure.json', {**row, 'error': traceback.format_exc(limit=40)})
        raise
    finally: dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True); parser.add_argument('--arm', choices=ARMS, required=True)
    args = parser.parse_args()
    with common_backend(): run(args.manifest, args.arm)
