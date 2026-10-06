"""Default-dry owned single-layer outer/inner checkpoint B/C/B, fixed six cards."""
import argparse
from contextlib import contextmanager
from datetime import timedelta
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import FunctionType, MethodType

import V8_eight_stream_fixed_six_calibration_v3 as owned

ROOT, GIB, UUIDS = owned.ROOT, 2**30, owned.UUIDS
IDENT = 'MLPOUTERCHECKPOINT6V1'
UNIT = 'grpo-lab-mlpoutercheckpoint6v1.service'
PORT = 29850
ORDER = ('baseline_before', 'candidate', 'baseline_after')
CONTRACT = {'length': 8767, 'layer': 5, 'hidden_size': 5376, 'intermediate_size': 21504,
    'input_seed': 32601, 'dtype': 'bfloat16', 'chunk': 1024, 'outer_checkpoint': 'nonreentrant',
    'baseline_inner_checkpoint': True, 'candidate_inner_checkpoint': False,
    'MLP_forward': 'original_installed_Gemma4TextMLP_BF16', 'all_arm_VJP': 'original_cached_full_BF16',
    'post_MLP_surrogate': 'nonreentrant_checkpoint_BF16_multiply_by_one', 'save_on_cpu': 'initial_forward_only',
    'order': list(ORDER), 'expected_native_FW_calls': [81, 54, 81], 'optimizer_steps': 0,
    'full_model_loaded': False, 'whole_model_60_layer_execution': False}
RESOURCE = {'physical_gpu_indices': list(range(6)), 'ports': [PORT], 'cpu_threads': 16,
    'host_ram_peak_gib_estimate': 16, 'host_ram_reserve_gib': 8,
    'per_gpu_peak_vram_gib_estimate': 8, 'per_gpu_peak_vram_gib_estimate_by_index': [8] * 6,
    'per_gpu_reserve_gib': 2, 'timeout_seconds': 300, 'timeout_stop_seconds': 30,
    'docker_slots': 0, 'disk_output_quota_gib': 4, 'disk_free_min_gib': 32}
require, digest, new_json, stamp = owned.require, owned.digest, owned.new_json, owned.stamp

# Exact original pre-Torch gate, only this component's namespace/resources.
_code = owned.memory_snapshot.__code__.replace(co_consts=tuple(
    24 if type(x) is int and x == 64 else 16 if type(x) is int and x == 48 else x
    for x in owned.memory_snapshot.__code__.co_consts))
memory_snapshot = FunctionType(_code, globals(), argdefs=owned.memory_snapshot.__defaults__)
for _name in ('execution_gate', 'wait_for_owner'):
    _old = getattr(owned, _name)
    globals()[_name] = FunctionType(_old.__code__, globals(), argdefs=_old.__defaults__, closure=_old.__closure__)
    globals()[_name].__kwdefaults__ = _old.__kwdefaults__


def owned_start(output, rank=None):
    artifact = output.parent
    require(output.is_absolute() and output.name == 'measurements' and artifact.name == IDENT,
        'Exact ROOT artifact measurements path required')
    owner_path, manifest_path = artifact / 'parent_owned_v1.json', artifact / 'manifest.json'
    wait_for_owner(artifact, owner_path)
    return execution_gate(artifact, owner_path, manifest_path, rank)


@contextmanager
def component_mlp_scope(module, enabled):
    """Single-layer discriminator only; never substitutes the full-policy guard."""
    import qat_short_outer_checkpoint_MLP_v2 as leaf
    require(type(module) is leaf.recomputed.RecomputedMLP and module._original_forward is leaf._MLP_FORWARD
        and 'forward' not in vars(module) and leaf.chunked.TOKEN_CHUNK == 1024,
        'Exact original component MLP/chunks required')
    if enabled: module.forward = MethodType(leaf._CHUNK_FORWARD, module)
    try:
        yield
    finally:
        if enabled and 'forward' in vars(module): del module.forward


def outer_mlp(module, inputs):
    from torch.utils.checkpoint import checkpoint
    import torch
    def body(value):
        value = module(value)
        # Reproduce the original post-feedforward checkpoint's completed-MLP
        # input dependency. The surrogate is identical in all arms, not a model.
        return checkpoint(lambda x: x * torch.ones((), dtype=x.dtype, device=x.device), value,
            use_reentrant=False, preserve_rng_state=False)
    return checkpoint(body, inputs, use_reentrant=False)


def measured(module, inputs, cotangent, device, enabled, cache, native, owner):
    import torch
    x, dy = inputs.to(device).requires_grad_(), cotangent.to(device)
    rng_cpu, rng_gpu = torch.get_rng_state().clone(), torch.cuda.get_rng_state(device).clone()
    torch.cuda.synchronize(device); torch.cuda.reset_peak_memory_stats(device)
    started = stamp()
    with component_mlp_scope(module, enabled):
        with torch.autograd.graph.save_on_cpu(pin_memory=False):
            value = outer_mlp(module, x)
        torch.cuda.synchronize(device); forward_end = stamp()
        value.backward(dy); torch.cuda.synchronize(device); end = stamp()
    require(torch.equal(rng_cpu, torch.get_rng_state()) and torch.equal(rng_gpu, torch.cuda.get_rng_state(device)),
        'Original zero-dropout checkpoint RNG changed')
    require(value.shape == x.grad.shape == x.shape and value.dtype == x.grad.dtype == torch.bfloat16
        and torch.isfinite(value).all().item() and torch.isfinite(x.grad).all().item()
        and all(p.grad is None for p in module.parameters()), 'Finite full FW/inputVJP and frozen operands required')
    peak = max(torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device))
    require(peak <= 8 * GIB, 'Actual component Torch8GiB cap exceeded')
    result = {'forward': value.detach().cpu().contiguous(), 'input_gradient': x.grad.detach().cpu().contiguous()}
    row = {'start': started, 'end': end, 'forward_seconds': (forward_end['monotonic_ns']-started['monotonic_ns'])/1e9,
        'backward_seconds': (end['monotonic_ns']-forward_end['monotonic_ns'])/1e9,
        'total_seconds': (end['monotonic_ns']-started['monotonic_ns'])/1e9,
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
        'peak_reserved_bytes': torch.cuda.max_memory_reserved(device),
        'native_FW_calls': native._METRICS['native_forward_calls'], 'cache_before_clear': cache.readout(),
        'RNG_exact': True, 'frozen_no_gradient': True, 'original_MLP_binding_restored': 'forward' not in vars(module),
        'actual_owned_memory': memory_snapshot(owner)}
    del value, x, dy
    return result, row


def measure(output, rank, manifest, owner):
    import torch
    from transformers import Gemma4TextConfig
    from safetensors.torch import save_file
    import actual_MLP_dense_cache_BCB_component_v2 as original
    import qat_native_marlin_shared_host_mlp_dense_cache_v1 as cached
    import qat_actor_native_marlin_linear_v4 as native
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextMLP
    from qat_recomputed_mlp_policy_v1 import RecomputedMLP
    torch.cuda.set_device(0); device = torch.device('cuda', 0)
    props = torch.cuda.get_device_properties(device)
    identity = owned.verify_physical_rank(rank, props)
    torch.cuda.reset_peak_memory_stats(device)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    receipt = original.receipt_gate({'actual_dense_inputs': {'path': str(original.INPUTS), 'sha256': original.INPUTS_SHA}})
    specs = {name.split('.')[-2]: original.runtime_spec(row['descriptor']['spec']) for name, row in receipt['copied_operands'].items()}
    packed_hashes = original.shared.read_json(original.PACKED)['raw_hashes']['tensor_sha256']
    prepared = {}
    native.clear_native_marlin_caches()
    for name in ('gate_proj', 'down_proj'):
        spec = specs[name]; native._native_prepared(spec, device)
        pair = native._CPU_CACHE[(spec['path'], spec['group_stems'], spec['group_shape'])]
        label = '|'.join(spec['group_stems'])
        require(all(original.shared.tensor_sha(value) == packed_hashes[label+'::'+kind]
            for value, kind in zip(pair, ('q', 'scales'))), 'Actual original prepared bytes changed')
        prepared[spec['group_stems']] = pair
    del pair
    native.clear_native_marlin_caches()
    config = Gemma4TextConfig(**original.shared.read_json(original.shared.BASE / 'config.json')['text_config'])
    generator = torch.Generator(device='cpu').manual_seed(CONTRACT['input_seed'])
    inputs = (torch.randn((1, 8767, 5376), generator=generator)/16).to(torch.bfloat16)
    cotangent = (torch.randn(inputs.shape, generator=generator)/128).to(torch.bfloat16)
    hashes = {'input': original.shared.tensor_sha(inputs), 'cotangent': original.shared.tensor_sha(cotangent)}
    setup = {'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
        'peak_reserved_bytes': torch.cuda.max_memory_reserved(device), 'actual_owned_memory': memory_snapshot(owner)}
    require(max(setup['peak_allocated_bytes'], setup['peak_reserved_bytes']) <= 8*GIB,
        'Actual setup Torch8GiB cap exceeded')
    saved, runs = {}, {}
    with original.mapped_dense(receipt) as dense:
        for phase, enabled, expected in zip(ORDER, (False, True, False), (81, 54, 81)):
            cache = cached.MLPDenseCache(original.INPUTS_SHA)
            vjp = cached.make_mlp_cached_native_vjp(cache)
            provider = lambda spec: prepared[spec['group_stems']]
            with torch.device('meta'): base = Gemma4TextMLP(config, 5)
            for name in ('gate_proj', 'up_proj', 'down_proj'):
                linear = getattr(base, name)
                linear.weight = torch.nn.Parameter(dense[name], requires_grad=False)
                linear._actor_native_marlin_spec = specs[name]
                fn = FunctionType(native._native_linear_forward.__code__, {**native.__dict__,
                    'native_marlin_fixed_base': lambda x,w,s: vjp.apply(x,w,s,provider)},
                    argdefs=native._native_linear_forward.__defaults__)
                linear.forward = MethodType(fn, linear)
            module = RecomputedMLP(base)
            native.clear_native_marlin_caches()
            try:
                saved[phase], row = measured(module, inputs, cotangent, device, enabled, cache, native, owner)
                require(row['native_FW_calls'] == expected and row['cache_before_clear']['copy_calls'] == 3
                    and row['cache_before_clear']['hits'] == 24
                    and row['cache_before_clear']['peak_retained_bytes'] == 693633024,
                    'Exactly81/54/81 nativeFW and same27 cached dense VJPs required')
                target = output / f'rank{rank}-{phase}.safetensors'
                save_file(saved[phase], str(target)); row['raw_tensors'] = {'path': str(target), 'sha256': digest(target)}
                row['tensor_sha256'] = {key: original.shared.tensor_sha(value) for key, value in saved[phase].items()}
            finally:
                cache.clear(); native.clear_native_marlin_caches()
                del module, base, linear, fn, provider, vjp
                gc.collect()
            require(cache.empty() and not native._CPU_CACHE and not native._GPU_CACHE, 'All phase caches must clear')
            row['cache_empty_after_clear'] = True; runs[phase] = row
    checks = {phase: {key: original.byte_compare(saved['baseline_before'][key], value)
        for key, value in saved[phase].items()} for phase in ('candidate', 'baseline_after')}
    passed = all(x['raw_bytes_exact'] and x['exact_equal'] for values in checks.values() for x in values.values())
    require(hashes == {'input': original.shared.tensor_sha(inputs), 'cotangent': original.shared.tensor_sha(cotangent)},
        'Identical B/C/B inputs required')
    prepared.clear()
    return {'kind': 'actual_MLP_outer_checkpoint_component_six_rank_v1', 'physical_index': rank,
        'GPU_uuid': identity['uuid'], 'pci_bus_id': identity['pci_bus_id'], 'strict_component_pass': passed,
        'source_bound': True, 'source_sha256': manifest['source_sha256'], 'optimizer_steps': 0,
        'contract': CONTRACT, 'runs': runs, 'checks': checks, 'input_sha256': hashes,
        'setup': setup, 'isolate_binding_component_not_full60_guard_admission': True,
        'actual_dense_inputs': {'path': str(original.INPUTS), 'sha256': original.INPUTS_SHA},
        'torch_peak_reserved_device_bytes': max(setup['peak_reserved_bytes'], *(x['peak_reserved_bytes'] for x in runs.values())),
        'whole_model_or_32k_qualified': False, 'actual_owned_memory': memory_snapshot(owner)}


def worker(output):
    rank = int(os.environ.get('RANK', '-1'))
    manifest, owner = owned_start(output, rank)
    import torch
    torch.distributed.init_process_group('gloo', timeout=timedelta(seconds=180))
    metadata = {'worker_pid': os.getpid(), 'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),
        'manifest_sha256': digest(output.parent/'manifest.json'), 'invocation_id': owner['invocation_id']}
    try:
        result = {**measure(output, rank, manifest, owner), **metadata}
        new_json(output/f'rank{rank}.json', result)
        require(result['strict_component_pass'], 'Strict raw B/C/B comparison failed')
        return result
    except Exception:
        new_json(output/f'rank{rank}-failed.json', {**metadata, 'traceback': traceback.format_exc()})
        raise
    finally:
        torch.distributed.destroy_process_group()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--worker', action='store_true')
    parser.add_argument('--output', type=Path); args = parser.parse_args(argv)
    if not args.execute:
        result = {'kind': 'actual_MLP_outer_checkpoint_component_six_CPU_plan_v1', 'CPU_dry_only': True,
            'id': IDENT, 'contract': CONTRACT, 'resource_request': RESOURCE, 'runtime_admission': False}
        print(json.dumps(result, indent=2, sort_keys=True)); return result
    require(args.output is not None, 'Explicit ROOT output required')
    if args.worker: return worker(args.output)
    manifest, owner = owned_start(args.output)
    args.output.mkdir(exist_ok=False)
    command = [sys.executable, '-m', 'torch.distributed.run', '--nnodes=1', '--nproc-per-node=6', '--max-restarts=0',
        '--master-addr=127.0.0.1', f'--master-port={PORT}', str(Path(__file__).resolve()), '--execute', '--worker',
        '--output', str(args.output)]
    subprocess.run(command, env={**os.environ, 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'}, check=True)
    rows = [json.loads((args.output/f'rank{rank}.json').read_text()) for rank in range(6)]
    require([row['physical_index'] for row in rows] == list(range(6)) and all(row['strict_component_pass']
        and row['source_bound'] and row['optimizer_steps'] == 0 and row['torch_peak_reserved_device_bytes'] <= 8*GIB
        and row['manifest_sha256'] == digest(args.output.parent/'manifest.json')
        and row['invocation_id'] == owner['invocation_id'] for row in rows)
        and len({(row['worker_pid'], row['worker_start_ticks']) for row in rows}) == 6,
        'Six exact closed B/C/B worker results and caps required')
    artifacts = sum(path.stat().st_size for path in args.output.rglob('*') if path.is_file())
    require(artifacts <= 4*GIB, 'Whole component artifact4GiB quota exceeded')
    result = {'kind': 'actual_MLP_outer_checkpoint_component_six_complete_v1', 'strict_component_pass': True,
        'source_bound': True, 'optimizer_steps': 0, 'rank_result_paths': [str(args.output/f'rank{x}.json') for x in range(6)],
        'manifest_sha256': digest(args.output.parent/'manifest.json'), 'invocation_id': owner['invocation_id'],
        'actual_owned_memory': memory_snapshot(owner), 'artifact_bytes': artifacts, 'whole_model_or_32k_qualified': False}
    new_json(args.output/'result.json', result); return result


if __name__ == '__main__': main()
