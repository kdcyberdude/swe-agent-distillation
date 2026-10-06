"""One checkpoint load, original V4 baseline then parallel calls, zero optimizer steps."""
from types import FunctionType

import exact_prefix_factory25_zero_step_worker_v3 as _same_state_worker_template_v1

for name, value in _same_state_worker_template_v1.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _same_state_worker_template_v1.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _same_state_worker_template_v1.__dict__:
        function = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = function

import resum_native_K6_call_parallel_comparison_v1 as benchmark

_prefix_preflight = preflight


def preflight(path):
    manifest, metadata, inputs = _prefix_preflight(path)
    require(manifest.get('comparison_branches') == ['baseline', 'call_parallel']
        and manifest.get('gradient_comparison') == 'named_unclipped_gradients_no_new_tolerance'
        and manifest.get('checkpoint_loads') == 1, 'Exact bounded same-state comparison required')
    return manifest, metadata, inputs


def reset_branch(policy, optimizer, device, cpu_rng, cuda_rng):
    import torch
    optimizer.zero_grad(set_to_none=True)
    require(all(parameter.grad is None for parameter in policy.parameters() if parameter.requires_grad),
        'Every named trainable gradient must be reset before a branch')
    torch.set_rng_state(cpu_rng)
    torch.cuda.set_rng_state(cuda_rng, device)
    require(torch.equal(torch.get_rng_state(), cpu_rng)
        and torch.equal(torch.cuda.get_rng_state(device), cuda_rng), 'Branch RNG reset differs')
    learner._ACCUMULATED = set()
    learner._ADAPTER_BEFORE = None
    learner._OPTIMIZER_STEPS = 0


def compare_gradients(baseline, candidate, device):
    """Report exact equality and deviations; neither imposes a new acceptance tolerance."""
    import torch
    import torch.distributed as dist
    from safetensors.torch import load_file
    require(baseline['named_local_gradients'] == candidate['named_local_gradients'],
        'Named original gradient dtypes/shapes/placements/optimizer IDs differ')
    left, right = load_file(baseline['path']), load_file(candidate['path'])
    require(set(left) == set(right), 'Named diagnostic gradient views differ')
    sums = torch.zeros(6, dtype=torch.float64)
    exact, maximum, rows = True, 0., []
    for row in baseline['named_local_gradients']:
        name = row['parameter_name']
        require(row['original_gradient_dtype'] in ('torch.bfloat16', 'torch.float32'),
            'Exact saved views support only the actual BF16/FP32 gradient dtypes')
        a, b = left[name + '.local_fp32'], right[name + '.local_fp32']
        require(a.dtype == b.dtype == torch.float32 and a.shape == b.shape
            and torch.isfinite(a).all() and torch.isfinite(b).all(), 'Finite same-shaped FP32 views required')
        equal = torch.equal(a, b) and torch.equal(left[name + '.local_bf16'], right[name + '.local_bf16'])
        delta, af, bf = b.double() - a.double(), a.double(), b.double()
        difference = float(delta.abs().max()) if delta.numel() else 0.
        unequal = int(torch.count_nonzero(a != b))
        sums += torch.tensor([float(delta.square().sum()), float(af.square().sum()),
            float(bf.square().sum()), float((af * bf).sum()), unequal, a.numel()], dtype=torch.float64)
        maximum = max(maximum, difference)
        exact &= equal
        rows.append({'parameter_name': name, 'exact_equal': equal,
            'unequal_elements': unequal, 'max_abs_difference': difference})
    global_sums = sums.to(device)
    dist.all_reduce(global_sums, op=dist.ReduceOp.SUM)
    gate = torch.tensor(int(exact), device=device)
    dist.all_reduce(gate, op=dist.ReduceOp.MIN)
    global_max = torch.tensor(maximum, dtype=torch.float64, device=device)
    dist.all_reduce(global_max, op=dist.ReduceOp.MAX)
    diff, base, cand, dot, unequal, elements = global_sums.tolist()
    require(base > 0 and cand > 0, 'Both exact workload gradients must be nonzero')
    return {'scope': 'named_unclipped_gradients_no_new_tolerance',
        'all_six_ranks_exact_equal': bool(gate.item()), 'comparison_tolerance': None,
        'global_unequal_elements': int(unequal), 'global_elements': int(elements),
        'global_max_abs_difference': global_max.item(),
        'global_relative_l2_difference': (diff / base) ** .5,
        'global_cosine_similarity': dot / (base * cand) ** .5,
        'local_named_gradients': rows, 'production_admission': False,
        'interpretation': 'Direct pre-clipping gradients. No AdamW reconstruction or new acceptance tolerance.'}


def run(path):
    import torch
    import torch.distributed as dist
    from learner_suffix_discriminator_v2 import atomic_new_json
    started = time.monotonic()
    manifest, metadata, inputs, output, rank, identity = owned_start(path)
    evidence = {'rank': rank, **identity, 'worker_pid': os.getpid(),
        'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'invocation_id': os.environ['INVOCATION_ID'], 'worker_cgroup': Path('/proc/self/cgroup').read_text().strip(),
        'manifest_sha256': controls.digest(path), 'source_sha256': manifest['source_sha256'],
        'optimizer_steps': 0, 'checkpoint_loads': 1, 'optimizer_admission': False, 'production_admission': False}
    atomic_new_json(output / f'rank_{rank}_started.json', evidence)
    try:
        before_files = immutable_inputs(manifest)
        with benchmark.factory25_scope():
            policy, optimizer, device, before_state = load_checkpoint1(manifest, metadata, rank)
            loaded = time.monotonic()
            def forbidden_step(*args, **kwargs):
                raise RuntimeError('Comparison optimizer steps are forbidden')
            optimizer.step = forbidden_step
            cpu_rng = torch.get_rng_state().clone()
            cuda_rng = torch.cuda.get_rng_state(device).clone()
            branches = {}
            for branch in ('baseline', 'call_parallel'):
                branch_output = output / branch
                if rank == 0: branch_output.mkdir(mode=0o700)
                dist.barrier()
                reset_branch(policy, optimizer, device, cpu_rng, cuda_rng)
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
                dist.barrier()
                branch_started = time.monotonic()
                result = benchmark.run_branch(policy, optimizer, inputs, device,
                    branch_output / 'original_native_audit', manifest['source_sha256'], branch)
                torch.cuda.synchronize(device)
                dist.barrier()
                elapsed = time.monotonic() - branch_started
                require(state_summary(optimizer.state_dict()) == before_state, 'Branch changed restored AdamW state')
                require(torch.equal(torch.get_rng_state(), cpu_rng)
                    and torch.equal(torch.cuda.get_rng_state(device), cuda_rng), 'Branch changed restored RNG state')
                gradient_report = save_gradients(policy, optimizer, branch_output, rank, result)
                # The inherited serializer's historically named fields describe
                # either branch's identical actual pre-clipping gradient view.
                branches[branch] = {**result, 'diagnostic_gradients': gradient_report,
                    'native_audit_backward_and_objective_check_seconds': elapsed,
                    'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(device),
                    'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(device)}
                atomic_new_json(branch_output / f'rank_{rank}_result.json', {**evidence, **branches[branch]})
            comparison = compare_gradients(branches['baseline']['diagnostic_gradients'],
                branches['prefix']['diagnostic_gradients'], device)
            times = torch.tensor([branches[branch]['backward_seconds'] for branch in ('baseline', 'call_parallel')],
                dtype=torch.float64, device=device)
            dist.all_reduce(times, op=dist.ReduceOp.MAX)
            baseline_seconds, parallel_seconds = times.tolist()
            require(baseline_seconds > 0 and parallel_seconds > 0, 'Positive actual synchronized backward times required')
            optimizer.zero_grad(set_to_none=True)
            require(all(parameter.grad is None for parameter in policy.parameters() if parameter.requires_grad),
                'Diagnostic process must finish with every gradient cleared')
        require(immutable_inputs(manifest) == before_files, 'Checkpoint or fresh input files changed')
        atomic_new_json(output / f'rank_{rank}_result.json', {**evidence, 'branches': branches,
            'gradient_comparison': comparison, 'CPU_CUDA_RNG_exact': True, 'AdamW_state_unchanged': True,
            'published_checkpoint_files_unchanged': True, 'checked_input_file_sha256': before_files,
            'candidate_checkpoint_consumption': False, 'branch_order': ['baseline', 'call_parallel'],
            'backward_elapsed_max_rank_seconds': {'baseline': baseline_seconds, 'call_parallel': parallel_seconds},
            'backward_elapsed_fraction': parallel_seconds / baseline_seconds,
            'backward_half_elapsed_observed': parallel_seconds <= baseline_seconds / 2,
            'end_to_end_half_elapsed_verified': False, 'production_call_parallel_admission': False,
            'timing_scope': 'One fixed baseline-first comparison; shared checkpoint load; no step/export. '
                'Saved gradient I/O excluded from backward time. No end-to-end speed claim.',
            'load_restore_and_preflight_seconds': loaded - started,
            'worker_elapsed_seconds': time.monotonic() - started})
    except Exception:
        atomic_new_json(output / f'rank_{rank}_failure.json', {**evidence, 'error': traceback.format_exc(limit=40)})
        raise
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    run(parser.parse_args().manifest)
