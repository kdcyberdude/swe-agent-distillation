"""Preserved V1 loading, with checked immutable inputs and measured no-step run."""
from types import FunctionType

import exact_prefix_factory25_zero_step_worker_v1 as _prefix_worker_source_v2

for name, value in _prefix_worker_source_v2.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _prefix_worker_source_v2.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _prefix_worker_source_v2.__dict__:
        function = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = function


_preflight_v1 = preflight


def preflight(path):
    manifest, metadata, inputs = _preflight_v1(path)
    require(manifest.get('production_admission') is False
        and manifest.get('comparison_tolerance') is None,
        'Diagnostic benchmark cannot admit production or guess gradient tolerance')
    return manifest, metadata, inputs


def immutable_inputs(manifest):
    export = Path(manifest['update_dir']).resolve()
    paths = [export / name for name in ('training_state.json', 'adapter_model.safetensors',
        'adapter_manifest.json', 'adapter_config.json')]
    paths += [export / f'{name}-rank{rank}.{suffix}' for rank in range(6)
        for name, suffix in (('update', 'json'), ('optimizer', 'pt'), ('rng', 'pt'))]
    paths += [Path(manifest[name]) for name in ('benchmark_prepared_rollouts',
        'benchmark_provenance', 'benchmark_native_current_values')]
    return {str(path): controls.digest(controls.pinned(path, manifest['source_sha256'])) for path in paths}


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
        'optimizer_steps': 0, 'optimizer_admission': False, 'production_admission': False}
    atomic_new_json(output / f'rank_{rank}_started.json', evidence)
    try:
        before_files = immutable_inputs(manifest)
        with benchmark.factory25_scope():
            policy, optimizer, device, before_state = load_checkpoint1(manifest, metadata, rank)
            loaded = time.monotonic()
            def forbidden_step(*args, **kwargs):
                raise RuntimeError('Benchmark optimizer steps are forbidden')
            optimizer.step = forbidden_step
            cpu_rng = torch.get_rng_state().clone()
            cuda_rng = torch.cuda.get_rng_state(device).clone()
            result = benchmark.run(policy, optimizer, inputs, device,
                output / 'original_native_audit', manifest['source_sha256'])
            finished_backward = time.monotonic()
            require(state_summary(optimizer.state_dict()) == before_state, 'Benchmark changed restored AdamW state')
            require(torch.equal(torch.get_rng_state(), cpu_rng)
                and torch.equal(torch.cuda.get_rng_state(device), cuda_rng),
                'Benchmark changed restored CPU/CUDA RNG state')
            gradients = save_gradients(policy, optimizer, output, rank, result)
        require(immutable_inputs(manifest) == before_files, 'Benchmark checkpoint or fresh input files changed')
        atomic_new_json(output / f'rank_{rank}_result.json', {**evidence, **result,
            'diagnostic_gradients': gradients, 'CPU_CUDA_RNG_exact': True, 'AdamW_state_unchanged': True,
            'published_checkpoint_files_unchanged': True, 'checked_input_file_sha256': before_files,
            'candidate_checkpoint_consumption': False, 'load_restore_and_preflight_seconds': loaded - started,
            'native_audit_plus_backward_seconds': finished_backward - loaded,
            'worker_elapsed_seconds': time.monotonic() - started,
            'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(device),
            'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(device)})
    except Exception:
        atomic_new_json(output / f'rank_{rank}_failure.json', {**evidence, 'error': traceback.format_exc(limit=40)})
        raise
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    run(parser.parse_args().manifest)
