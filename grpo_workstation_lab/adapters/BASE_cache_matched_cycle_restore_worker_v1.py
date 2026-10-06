"""Fresh six-rank original full-state restore of an isolated diagnostic export."""
from BASE_cache_matched_cycle_common_v1 import *


def owned_restore_start(path, arm):
    def restore_preflight(actual):
        manifest, _, inputs = preflight(actual)
        _, metadata = validate_diagnostic_export(actual, manifest, arm)
        inputs['_actual_previous_update'] = phase_record(actual, manifest, arm, 'update', int(os.environ['LOCAL_RANK']))
        return manifest, metadata, inputs
    return FunctionType(owned_start.__code__, {**owned_start.__globals__, 'preflight': restore_preflight},
        argdefs=owned_start.__defaults__, closure=owned_start.__closure__)(path)


def run(path, arm):
    import torch
    import torch.distributed as dist
    import qat_bf16_softcap_logprobs_v1 as scoring
    started = time.monotonic()
    manifest, metadata, inputs, artifact, rank, identity = owned_restore_start(path, arm)
    output = artifact / arm / 'restore'
    require(output.is_dir(), 'Coordinator must create exact fresh restore directory before child startup')
    row = evidence(path, manifest, rank, identity, arm, 'restore')
    atomic_new_json(output / f'rank_{rank}_started.json', {**row, 'optimizer_steps': 0})
    try:
        immutable = frozen.immutable_inputs(manifest)
        update = artifact / arm / 'updated'
        previous = inputs['_actual_previous_update']
        require(previous['worker_pid'] != os.getpid(), 'Fresh restore must use new worker processes')
        with benchmark.factory25_scope():
            policy = learner.factory.make_policy(learner.BASE)
            policy, _ = learner.factory.init_policy(policy, learner.BASE)
            base_before = learner.old.frozen_base_fingerprints(policy)
            policy.eval(); device = torch.device('cuda', rank)
            optimizer = torch.optim.AdamW((parameter for parameter in policy.parameters() if parameter.requires_grad), lr=1e-5)
            learner.old.resum.load_adapter(policy, update)
            expected = learner.adapter_checksum(learner.old.resum.adapter_state(policy))
            require(expected == metadata['adapter_sha256'], 'Exported BF16 adapter bytes differ')
            loaded = time.monotonic()
            segment = inputs['rollouts'][0].segments[0]
            ids = torch.tensor(segment.input_ids, dtype=torch.long, device=device)
            positions = torch.tensor([index for index, active in enumerate(segment.action_mask) if active],
                dtype=torch.long, device=device)

            def evaluate():
                with torch.no_grad():
                    hidden = policy(ids[None]).squeeze(0)
                    scores = scoring.selected_logprobs(hidden, policy.lm_head, ids, positions,
                        chunk_size=128, softcap=policy.config.final_logit_softcapping).detach().cpu()
                require(torch.isfinite(scores).all() and scores.numel() == positions.numel(),
                    'Original full genuine segment scores must be finite')
                return scores

            before = evaluate()
            target = next(parameter for name, parameter in policy.named_parameters() if name.endswith('lora_B.weight'))
            with torch.no_grad(): (target.to_local() if hasattr(target, 'to_local') else target).add_(.125)
            require(learner.adapter_checksum(learner.old.resum.adapter_state(policy)) != expected,
                'Original adapter perturbation must be effective')
            learner.restore_resume(policy, optimizer, update, rank, device)
            saved_rng = torch.load(update / f'rng-rank{rank}.pt', map_location='cpu', weights_only=True)
            require(torch.equal(torch.get_rng_state(), saved_rng['cpu'])
                and torch.equal(torch.cuda.get_rng_state(device), saved_rng['cuda']), 'Original CPU/CUDA RNG restore differs')
            actual_state = state_summary(optimizer.state_dict())
            expected_state = state_summary(torch.load(update / f'optimizer-rank{rank}.pt', map_location=device, weights_only=True))
            require(actual_state == expected_state == previous['optimizer_state'] and actual_state['tensor_count'] > 0
                and actual_state['optimizer_step_values'] and set(actual_state['optimizer_step_values']) == {1.},
                'All original AdamW tensor/step states must restore exactly')
            restored = learner.adapter_checksum(learner.old.resum.adapter_state(policy))
            require(restored == expected, 'Original resumed BF16 adapter differs from export')
            restored_rng = rng_summary(device)
            require(restored_rng == previous['CPU_CUDA_RNG'], 'Fresh restored RNG must equal actual saved update RNG')
            after = evaluate()
            require(torch.equal(before, after), 'Exported and fully resumed genuine segment scores differ')
            require(rng_summary(device) == restored_rng, 'Full exported-versus-restored score checks changed saved RNG')
            require(learner.old.frozen_base_fingerprints(policy) == base_before,
                'Frozen base sentinels changed during original restore checks')
            atomic_new_json(output / f'rank_{rank}_result.json', {**row,
                'status': 'diagnostic_fresh_restore_complete', 'optimizer_steps': 0,
                'adapter_sha256': restored, 'optimizer_state': actual_state, 'CPU_CUDA_RNG': restored_rng,
                'CPU_CUDA_RNG_exact': True, 'exported_vs_restored_scores_exact': True,
                'frozen_base_sentinels_unchanged': True, 'sampled_action_scores': after.tolist(),
                'input_tokens': len(segment.input_ids), 'sampled_actions': len(after),
                'evaluation_scope': 'full_original_group1_rollout0_segment0_custom_policy_export_vs_restore',
                'custom_forward_native_actor_parity_claim': False,
                'phase_seconds': {'startup_preflight_export_checks_model_init': loaded - started,
                    'full_segment_perturb_restore_AdamW_RNG_adapter_score_checks': time.monotonic() - loaded},
                'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(device)})
        require(immutable == frozen.immutable_inputs(manifest), 'Captured input/proof files changed during fresh restore')
        print(json.dumps({'event': 'diagnostic_fresh_restore_complete', 'rank': rank, 'arm': arm}), flush=True)
    except Exception:
        atomic_new_json(output / f'rank_{rank}_failure.json', {**row, 'error': traceback.format_exc(limit=40)})
        raise
    finally: dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True); parser.add_argument('--arm', choices=ARMS, required=True)
    args = parser.parse_args()
    with common_backend(): run(args.manifest, args.arm)
