"""Same original V4 call geometry/objective, baseline versus bounded CPU cache."""
import time
import exact_prefix_factory25_same_state_comparison_v1 as original
import qat_native_marlin_short_CPU_cache_scope_v1 as storage

prepare = original.prepare
factory25_scope = original.factory25_scope


def run_branch(policy, optimizer, inputs, device, audit_directory, source_pins, branch):
    import torch
    import torch.distributed as dist
    import resum_grpo_training_native_value_v4 as learner
    if branch not in ('baseline', 'whole_cpu_cache'):
        raise ValueError('Only one baseline then one whole CPU cache branch allowed')
    bounds = storage.workload_bounds(inputs)
    memory = None
    if branch == 'whole_cpu_cache':
        memory = storage.actual_memory_gate(inputs)
        allowed = torch.tensor(int(bounds['whole_CPU_cache_shape_eligible']
            and memory['whole_CPU_cache_memory_eligible']), device=device)
        dist.all_reduce(allowed, op=dist.ReduceOp.MIN)
        if not allowed.item():
            raise RuntimeError('Whole CPU cache refused before allocation: ' + str({'bounds': bounds, 'memory': memory}))
    selected_outputs, output_hash_seconds = [], 0.
    original_selected = learner.old.resum.selected_logprobs
    def observed_selected(hidden, head, ids, positions, **kwargs):
        nonlocal output_hash_seconds
        scores = original_selected(hidden, head, ids, positions, **kwargs)
        started = time.monotonic()
        selected_outputs.append({'call_ordinal': len(selected_outputs), 'input_shape': list(ids.shape),
            'input_ids_sha256': storage._tensor_sha(ids.detach().cpu()),
            'action_positions_sha256': storage._tensor_sha(positions.detach().cpu()),
            'selected_output_shape': list(scores.shape), 'selected_output_dtype': str(scores.dtype),
            'selected_output_sha256': storage._tensor_sha(scores.detach().cpu()),
            'head_chunk_size': kwargs['chunk_size'], 'softcap': kwargs['softcap']})
        output_hash_seconds += time.monotonic() - started
        return scores
    with storage.cache_scope(inputs, request_whole=branch == 'whole_cpu_cache') as profile:
        learner.old.resum.selected_logprobs = observed_selected
        try:
            # Both branches execute exactly the effective baseline's original
            # backward_segment and equal-round schedule; no prefix batching.
            result = original.run_branch(policy, optimizer, inputs, device, audit_directory, source_pins, 'baseline')
        finally:
            learner.old.resum.selected_logprobs = original_selected
    if len(profile['prepared_buffers']) != 240 or profile['prepared_unique_bytes'] != storage.FULL_CPU_BYTES:
        raise RuntimeError('All240 exact original packed groups and whole-checkpoint byte count required')
    if branch == 'baseline':
        inputs['_baseline_prepared_buffers'] = profile['prepared_buffers']
        inputs['_baseline_selected_outputs'] = selected_outputs
    elif profile['prepared_buffers'] != inputs['_baseline_prepared_buffers']:
        raise RuntimeError('Same-state whole CPU cache packed/scales bytes differ from original V4')
    if len(selected_outputs) != result['training_macro_rounds']:
        raise RuntimeError('Every actual original-call selected forward output required')
    same_outputs = branch == 'whole_cpu_cache' and selected_outputs == inputs['_baseline_selected_outputs']
    return {**result, 'branch': branch, 'cache_profile': profile, 'cache_memory_admission': memory,
        'actual_learner_selected_forward_outputs': selected_outputs,
        'actual_selected_forward_output_hash_seconds': output_hash_seconds,
        'all_original_call_selected_forward_outputs_exact_equal': same_outputs,
        'forward_output_scope': 'Actual unchanged learner selected surrogate-forward logprobs for every scheduled '
            'original call (all real action positions) and explicit padding. These are not actor native CURRENT receipts. '
            'Direct Marlin activation cold/warm evidence remains limited to the previous six sampled groups.',
        'all240_packed_buffers_match_baseline': branch == 'whole_cpu_cache',
        'runtime_storage_exception': 'Diagnostic only; whole prepared CPU retention. Same V4 packing/forward/inputVJP, '
            'same V25 factory and norm GPU releases, original call geometry, head128, native values and objective.',
        'timing_scope': 'Actual backward includes first-use hashing of all240 existing CPU prepared buffers and selected '
            'forward outputs of every original scheduled call in each branch. '
            'Preparation wall time excludes hashing; includes loading/transfer/repack/scale permutation/D2H. '
            'Do not infer an isolated GPU-repack kernel time or end-to-end speedup.',
        'production_admission': False, 'end_to_end_half_elapsed_verified': False}
