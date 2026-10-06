"""Root-owned benchmark worker; restore checkpoint1 exactly, save local gradients."""
import ast
import copy
import inspect
from types import FunctionType

import resum_native_K6_restore_only_v1 as restore
import exact_prefix_factory25_zero_step_benchmark_v2 as benchmark

for name, value in restore.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value


_preflight = ast.parse(inspect.getsource(restore.preflight))
_preflight.body[0].name = '_original_preflight'
for node in ast.walk(_preflight):
    if isinstance(node, ast.Constant) and node.value == 'resum_native_K6_restore_parent_v1':
        node.value = 'exact_prefix_factory25_zero_step_parent_v1'
    elif isinstance(node, ast.Constant) and node.value == r'RESUMNATIVEK6RESTORE[0-9]+':
        node.value = r'RESUMEXACTPREFIX[A-Z0-9]{1,48}'
exec(compile(ast.fix_missing_locations(_preflight), __file__, 'exec'), globals())


def preflight(path):
    manifest, metadata, _ = _original_preflight(path)
    require(manifest.get('benchmark_mode') == 'same_checkpoint1_fresh_group2_zero_step'
        and manifest.get('candidate_checkpoint_consumption') is False
        and manifest.get('diagnostic_local_gradients') is True, 'Explicit no-step benchmark and gradient scope required')
    pins = manifest['source_sha256']
    inputs = benchmark.prepare(*(controls.pinned(manifest[name], pins) for name in
        ('benchmark_prepared_rollouts', 'benchmark_provenance', 'benchmark_native_current_values')),
        Path(manifest['update_dir']))
    require(not inputs['zero_variance'], 'A genuine zero-variance group is skipped, not a speed benchmark')
    return manifest, metadata, inputs


# Preserve the existing exact process/resource/lease ownership and original
# loader/state verification; replace only its score/perturbation experiment.
_run = copy.deepcopy(restore._restore_tree.body[0])
_header_end = next(index for index, node in enumerate(_run.body) if isinstance(node, ast.Assign)
    and ast.unparse(node.targets[0]) == 'evidence')
_owned = ast.parse('def owned_start(path):\n    pass\n')
_owned.body[0].body = _run.body[:_header_end] + ast.parse('return manifest, metadata, segment, output, rank, identity').body
exec(compile(ast.fix_missing_locations(_owned), __file__, 'exec'), globals())
_try = next(node for node in _run.body if isinstance(node, ast.Try))
_load = ast.parse('def load_checkpoint1(manifest, metadata, rank):\n    import torch\n').body[0]
_selected = {'policy', '(policy, _)', 'device', 'optimizer', 'update', 'expected_adapter',
    'saved_rng', 'actual_state', 'expected_state', 'restored_adapter'}
for node in _try.body:
    text = ast.unparse(node)
    if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) in _selected:
        if ast.unparse(node.targets[0]) == 'expected_adapter':
            node = ast.parse("expected_adapter = metadata['adapter_sha256']").body[0]
        _load.body.append(node)
        if ast.unparse(node.targets[0]) == 'policy':
            _load.body += ast.parse("policy.text_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})").body
    elif isinstance(node, ast.Expr) and text.startswith('learner.restore_resume('):
        _load.body.append(node)
    elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and text.startswith('require(') and any(
        message in text for message in ('CPU/CUDA RNG restore differs', 'optimizer tensor/step state did not restore exactly',
            'restored BF16 adapter differs from exported checkpoint')):
        _load.body.append(node)
_load.body += ast.parse("policy.train()\nreturn policy, optimizer, device, actual_state").body
_calls = [ast.unparse(node.func) for node in ast.walk(_load) if isinstance(node, ast.Call)]
require(_calls.count('learner.factory.make_policy') == _calls.count('learner.factory.init_policy')
    == _calls.count('learner.restore_resume') == 1 and 'optimizer.step' not in _calls,
    'Exact one unchanged loader/AdamW-RNG restoration and no optimizer step required')
exec(compile(ast.fix_missing_locations(ast.Module(body=[_load], type_ignores=[])), __file__, 'exec'), globals())


def save_gradients(policy, optimizer, output, rank, result):
    """Named local shards retain actual dtype and explicit FP32/BF16 views."""
    import torch
    from safetensors.torch import save
    saved = optimizer.state_dict()
    state_ids = {id(parameter): state_id for live, recorded in zip(optimizer.param_groups, saved['param_groups'], strict=True)
        for parameter, state_id in zip(live['params'], recorded['params'], strict=True)}
    tensors, rows = {}, []
    for name, parameter in policy.named_parameters():
        if not parameter.requires_grad: continue
        require(parameter.grad is not None, 'Every trainable named local gradient required')
        gradient = parameter.grad
        local = (gradient.to_local() if hasattr(gradient, 'to_local') else gradient).detach().cpu().contiguous()
        require(torch.isfinite(local).all(), 'Finite named local diagnostic gradient required')
        tensors[name + '.local_fp32'] = local.float().clone()
        tensors[name + '.local_bf16'] = local.to(torch.bfloat16).clone()
        rows.append({'parameter_name': name, 'original_gradient_dtype': str(local.dtype),
            'global_shape': list(gradient.shape), 'local_shape': list(local.shape),
            'placements': [str(item) for item in getattr(gradient, 'placements', ())],
            'optimizer_state_id': state_ids[id(parameter)], 'bf16_view_is_cast': local.dtype != torch.bfloat16})
    require(rows, 'Nonempty diagnostic gradient set required')
    path = output / f'gradients-rank{rank}.safetensors'
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'wb') as stream: stream.write(save(tensors)); stream.flush(); os.fsync(stream.fileno())
    return {'path': str(path), 'sha256': controls.digest(path), 'named_local_gradients': rows,
        'optimizer_param_groups': [{key: value for key, value in group.items() if key != 'params'} for group in saved['param_groups']],
        'candidate_gradients_before_clipping': True, 'candidate_global_clip_scale': min(1., 1. / (result['grad_norm'] + 1e-6)),
        'baseline_moment_reconstruction_exact_gradient_claim': False,
        'comparison_tolerance': None, 'scope': 'Actual local gradient views. AdamW moment reconstruction is clipped and can include low-precision rounding; no equality tolerance or speed claim is inferred.'}


def run(path):
    import torch
    import torch.distributed as dist
    from learner_suffix_discriminator_v2 import atomic_new_json
    manifest, metadata, inputs, output, rank, identity = owned_start(path)
    evidence = {'rank': rank, **identity, 'worker_pid': os.getpid(),
        'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'invocation_id': os.environ['INVOCATION_ID'], 'worker_cgroup': Path('/proc/self/cgroup').read_text().strip(),
        'manifest_sha256': controls.digest(path), 'source_sha256': manifest['source_sha256'], 'optimizer_steps': 0}
    atomic_new_json(output / f'rank_{rank}_started.json', evidence)
    try:
        with benchmark.factory25_scope():
            policy, optimizer, device, before_state = load_checkpoint1(manifest, metadata, rank)
            def forbidden_step(*args, **kwargs): raise RuntimeError('Benchmark optimizer steps are forbidden')
            optimizer.step = forbidden_step
            cpu_rng = torch.get_rng_state().clone(); cuda_rng = torch.cuda.get_rng_state(device).clone()
            result = benchmark.run(policy, optimizer, inputs, device, output / 'original_native_audit', manifest['source_sha256'])
            require(state_summary(optimizer.state_dict()) == before_state, 'Benchmark changed restored AdamW state')
            require(torch.equal(torch.get_rng_state(), cpu_rng) and torch.equal(torch.cuda.get_rng_state(device), cuda_rng),
                'Benchmark changed restored CPU/CUDA RNG state')
            gradients = save_gradients(policy, optimizer, output, rank, result)
        atomic_new_json(output / f'rank_{rank}_result.json', {**evidence, **result, 'diagnostic_gradients': gradients,
            'CPU_CUDA_RNG_exact': True, 'AdamW_state_unchanged': True,
            'published_checkpoint_files_unchanged': True, 'candidate_checkpoint_consumption': False})
    except Exception:
        atomic_new_json(output / f'rank_{rank}_failure.json', {**evidence, 'error': traceback.format_exc(limit=40)})
        raise
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    run(parser.parse_args().manifest)
