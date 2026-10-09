"""Default-off real13187-token policy FWD/VJP memory screen; no GRPO update."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
UUID = 'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'
POLICY = {'attempt_index': 4, 'segment_index': 7, 'full_tokens': 13187,
          'prompt_tokens': 12755, 'action_tokens': 432, 'incoming': 'unit_FP32_selected_logprob_VJP',
          'CPU_threads': 1, 'host_RAM_bytes': 16 * 2**30, 'GPU_added_cap_MiB': 30000,
          'worker_seconds': 110, 'queue_seconds': 120, 'optimizer_steps': 0,
          'head_action_chunk_size': 128, 'query_tile': 512, 'original_learner8192_guard_modified': False}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def checkpoint_identity(expected):
    path = Path(expected['path'])
    stat = path.stat()
    require([stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns] == expected['stat'],
            'Frozen checkpoint stat identity changed')
    with path.open('rb') as stream:
        size = int.from_bytes(stream.read(8), 'little')
        require(hashlib.sha256(stream.read(size)).hexdigest() == expected['header_sha256'],
                'Frozen checkpoint topology/header changed')


def admit(plan, environment, affinity):
    require(plan.get('dispatch_allowed') is True and plan.get('default_off') is False,
            'Explicit root standalone memory admission required')
    require(plan['policy'] == POLICY and plan['UUID'] == UUID and plan['physical_GPU'] == 0
            and len(affinity) == 1 and environment.get('CUDA_VISIBLE_DEVICES') == UUID,
            'Actual13187/fullmask/GPU0/oneCPU policy changed')
    require(plan['genuine_GRPO_update_or_quality_claim'] is False
            and plan['partial_group_rewards'] == [0]*6, 'Partial group cannot authorize a GRPO update')
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Pinned policy/input/source changed: ' + path)
    require(sha(plan['record']['path']) == plan['record']['sha256'], 'Actual earned segment record changed')
    require(sha(plan['initial_adapter']['path']) == plan['initial_adapter']['sha256'], 'Initial adapter changed')
    for path, entry in plan['runtime_source_sha256'].items():
        require(sha(path) == sha(entry['local_source_copy']) == entry['sha256'],
                'Pinned installed native model source changed')
    authority = plan['earned_record_readout']
    require(sha(authority['path']) == authority['sha256'], 'Earned actual record authority changed')
    earned = json.loads(Path(authority['path']).read_text())
    require(earned['schema'] == 'e2b_graph_pending5_collector_independent_readout_v1'
            and earned['status'] == 'SIX_REAL_ATTEMPTS_MULTI_EPOCH_RECORDS_CLOSED'
            and earned['completed_indices'] == list(range(6)) and earned['pending_indices'] == []
            and earned['actual_real_rewards'] == [0]*6
            and earned['original_semantic_readout']['owned_cleanup_verified'] is True
            and earned['records'][4]['record'] == plan['record']
            and max(row['maximum_full_tokens'] for row in earned['records']) == 13187,
            'Only actual earned longest complete-record prefix6 can bind memory geometry')
    require(plan['kernel_sha256'] == sha(HERE/'e2b_query_tiled_attention_resume_20261008.py'),
            'Exact provisional query-tiled candidate source changed')
    checkpoint_identity(plan['checkpoint_identity'])


def run(plan_path, output):
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Fullmodel memory110s')))
    signal.setitimer(signal.ITIMER_REAL, POLICY['worker_seconds'])
    plan = json.loads(plan_path.read_text())
    admit(plan, os.environ, os.sched_getaffinity(0))
    require(not output.exists(), 'Fresh operation output required')
    output.mkdir(parents=True)
    write(output / 'executed-plan.json', plan)
    from e2b_actor_density_v1 import inherited_leases, LAB, sample
    from e2b_owner_snapshot_v2 import check_owners
    leases = inherited_leases((0,))
    baseline = sample(LAB)
    require(all(row['type'] == 'G' for row in baseline['gpus'][0]['owners']), 'Foreign GPU0 compute before model')
    baseline_used = baseline['gpus'][0]['memory_mib']

    def gate():
        snapshot, _ = check_owners(os.getpid(), (0,), baseline, output,
                                  graphics_exception=plan.get('graphics_session'))
        require(snapshot['gpus'][0]['memory_mib'] - baseline_used <= 30000, 'Actual added GPU0 cap exceeded')
        require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 <= 16 * 2**30, 'Host RAM cap exceeded')
        require(time.monotonic() - began <= 110, 'Whole worker cost cap exceeded')
        return snapshot

    from e2b_graph_cycle_resume_epoch_group_resume_20261008 import geometry, policy as policy_identity
    record = json.loads(Path(plan['record']['path']).read_text())
    geometry(record, 4, record['actor_identity'], record['cycle_id'])
    require(policy_identity(record['actor_identity']) == plan['common_policy'] and record['seed'] == 731735,
            'Actual input policy/seed binding changed')
    segment_raw = record['segments'][7]
    counts = record['request_token_counts'][7]
    require(len(segment_raw['input_ids']) == 13187 and counts == {'input_tokens': 12755, 'output_tokens': 432}
            and segment_raw['action_mask'] == [False] * 12755 + [True] * 432, 'No prefix/action truncation allowed')
    del record
    gate()
    import torch
    import e2b_grpo_native_v5 as native
    import e2b_query_tiled_attention_resume_20261008 as tiled
    import e2b_attention_candidate_v2_integration as attention
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
            and torch.cuda.device_count() == 1 and torch.cuda.get_device_capability(0) == (12, 0),
            'Pinned native Torch/one SM120 required')
    properties = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(30000 * 2**20 / properties.total_memory)
    flags = native.PRECISION_FLAGS
    previous = [getattr(owner, name) for owner, name in flags]
    original_attention = attention.attention_forward
    try:
        require(tiled.QUERY_TILE == 512, 'Frozen query tile differs')
        attention.attention_forward = tiled.attention_forward
        for owner, name in flags:
            setattr(owner, name, False)
        model_began = time.monotonic()
        model = native.make_policy(device='cuda:0')
        model_load_peak_allocated = torch.cuda.max_memory_allocated()
        model_load_peak_reserved = torch.cuda.max_memory_reserved()
        source = HERE / 'e2b_full_cycle_learner_v3.py'
        spec = importlib.util.spec_from_file_location('_actual13187_original_adapter_loader', source)
        loader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loader)
        loader.load_adapter(model, native, plan['initial_adapter']['path'], plan['initial_adapter']['sha256'])
        trainables = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        require(len(trainables) == 100 and all(p.dtype == torch.bfloat16 for _, p in trainables),
                'Original35q/15v rank32 BF16 trainable topology changed')
        require(model.text_model.is_gradient_checkpointing and model.config.use_cache is False,
                'Original nonreentrant model checkpoint/no-cache route required')
        parameter_bytes = sum(p.numel() * p.element_size() for _, p in trainables)
        # Explicit future-state residency stress only; no Adam state or optimizer is constructed.
        future_moments_reservation = torch.empty(2 * parameter_bytes, dtype=torch.uint8, device='cuda')
        future_moments_reservation.zero_()
        segment = native.objective.Segment.from_dict(segment_raw)
        torch.cuda.synchronize()
        loaded_seconds = time.monotonic() - model_began
        loaded = gate()
        loaded_allocated = torch.cuda.memory_allocated()
        loaded_peak_allocated = torch.cuda.max_memory_allocated()
        loaded_peak_reserved = torch.cuda.max_memory_reserved()
        with native.arithmetic_context() as calls:
            model.train()
            torch.cuda.reset_peak_memory_stats()
            forward_began = time.monotonic()
            scores = native.score_selected_actions(model, segment, chunk_size=128)
            torch.cuda.synchronize()
            forward_seconds = time.monotonic() - forward_began
            require(scores.shape == (432,) and scores.dtype == torch.float32 and bool(torch.isfinite(scores).all()),
                    'Original full selected-score geometry/finite check failed')
            forward_peak_allocated, forward_peak_reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
            forward_snapshot = gate()
            # Declared operation incoming, not a reward/advantage/GRPO loss.
            incoming = torch.ones_like(scores)
            backward_began = time.monotonic()
            gradients = torch.autograd.grad(scores, tuple(p for _, p in trainables), grad_outputs=incoming)
            torch.cuda.synchronize()
            backward_seconds = time.monotonic() - backward_began
            require(len(gradients) == 100 and all(g.shape == p.shape and g.dtype == p.dtype
                and bool(torch.isfinite(g).all()) for g, (_, p) in zip(gradients, trainables)),
                'Full original trainable local VJP geometry/finite check failed')
            require(all(p.grad is None for p in model.parameters()), 'Standalone operation must not accumulate/update optimizer state')
            final = gate()
        checkpoint_identity(plan['checkpoint_identity'])
        require(future_moments_reservation.numel() == 2 * parameter_bytes, 'Explicit reservation lifetime changed')
        score_sha = hashlib.sha256(memoryview(scores.detach().cpu().contiguous().numpy())).hexdigest()
        result = {'schema': 'e2b_query_tiled_fullmodel_retained13187_memory_screen_v1',
                  'status': 'ACTUAL_13187_QUERY_TILED_POLICY_FORWARD_AND_UNIT_VJP_MEMORY_SCREEN_COMPLETED',
                  'worker_sha256': sha(__file__), 'plan_sha256': sha(plan_path), 'record': plan['record'],
                  'initial_adapter': plan['initial_adapter'], 'physical_GPU': 0, 'UUID': UUID,
                  'capability': [12, 0], 'CPU_affinity': sorted(os.sched_getaffinity(0)), 'torch_threads': 1,
                  'inherited_leases': list(leases), 'full_tokens': 13187, 'actual_prompt_tokens': 12755,
                  'actual_action_tokens': 432, 'actual_input_and_mask_unchanged': True,
                  'model_nonreentrant_checkpoint': True, 'head_checkpoint_action_chunk_size': 128, 'nested_query_checkpoint_size': 512,
                  'incoming_synthetic_unit_VJP_not_advantage': True,
                  'query_tile': 512, 'attention_kernel_sha256': sha(HERE/'e2b_query_tiled_attention_resume_20261008.py'),
                  'probabilities_exported': False, 'optimizer_created': False,
                  'real_reward_or_sampling_or_objective_changed': False,
                  'trainable_count': 100, 'trainable_bytes': parameter_bytes,
                  'future_moments_shape_reservation_bytes': future_moments_reservation.numel(),
                  'model_load_peak_allocated_bytes': model_load_peak_allocated,
                  'model_load_peak_reserved_bytes': model_load_peak_reserved,
                  'loaded_adapter_and_reservation_peak_allocated_bytes': loaded_peak_allocated,
                  'loaded_adapter_and_reservation_peak_reserved_bytes': loaded_peak_reserved,
                  'baseline_GPU0_used_MiB': baseline_used, 'loaded_GPU0_used_MiB': loaded['gpus'][0]['memory_mib'],
                  'forward_GPU0_used_MiB': forward_snapshot['gpus'][0]['memory_mib'],
                  'final_GPU0_used_MiB': final['gpus'][0]['memory_mib'], 'loaded_allocated_bytes': loaded_allocated,
                  'forward_peak_allocated_bytes': forward_peak_allocated, 'forward_peak_reserved_bytes': forward_peak_reserved,
                  'forward_VJP_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                  'forward_VJP_peak_reserved_bytes': torch.cuda.max_memory_reserved(),
                  'whole_worker_peak_allocated_bytes': max(loaded_peak_allocated, torch.cuda.max_memory_allocated()),
                  'whole_worker_peak_reserved_bytes': max(loaded_peak_reserved, torch.cuda.max_memory_reserved()),
                  'model_load_and_initial_adapter_seconds': loaded_seconds, 'forward_seconds_diagnostic': forward_seconds,
                  'backward_seconds_diagnostic': backward_seconds, 'attention_operation_ledger': calls,
                  'selected_score_F32_payload_sha256': score_sha, 'all100_trainable_VJPs_finite': True,
                  'worker_seconds': time.monotonic() - began,
                  'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                  'actual_K6_loss_or_optimizer_peak_equivalence': False,
                  'original_8192_learner_admission_unchanged': True, '12288_or32768_qualification': False,
                  'whole_model_numerical_accuracy_qualified': False, 'genuine_GRPO_update': False,
                  'quality_or_controlled_performance_qualified': False, 'automatic_promotion': False}
    finally:
        attention.attention_forward = original_attention
        for (owner, name), value in zip(flags, previous):
            setattr(owner, name, value)
        signal.setitimer(signal.ITIMER_REAL, 0)
    require(attention.attention_forward is original_attention
            and [getattr(owner, name) for owner, name in flags] == previous,
            'Original attention method/precision flags restoration failed')
    result['native_attention_method_restored_in_finally'] = True
    result['original_precision_flags_restored'] = True
    write(output / 'fullmodel-memory-screen.json', result)
    print(json.dumps({'status': result['status'], 'worker_seconds': result['worker_seconds']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.run:
        require(args.plan and args.output, 'Exact admitted plan/output required')
        run(args.plan, args.output)
    else:
        print(json.dumps({'dispatch_allowed': False, 'GPU_calls': 0, 'framework_imports': 0}))
