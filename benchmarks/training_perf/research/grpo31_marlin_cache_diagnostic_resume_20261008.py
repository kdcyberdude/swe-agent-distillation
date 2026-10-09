"""Default-off current31B Marlin cache diagnostic; no actor/model/update.

Retained genuine learner norm rows repeat to the original1024-row primitive.
Synchronization and preparation observers make all timings diagnostic only.
"""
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

ROOT = Path(__file__).resolve().parents[3]
UUID = 'GPU-1738707b-dfa6-96df-839a-a291d4272011'
ARMS = ('mirror', 'gpu_only', 'gpu_only_host_input')
STAGES = ('cold', 'warm', 'GPU_evicted', 'other_layer_then_return')


def require(ok, text):
    if not ok:
        raise ValueError(text)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1 << 20), b''):
            digest.update(part)
    return digest.hexdigest()


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')


def prepare_contract(plan):
    require(plan['schema'] == 'grpo31_current_marlin_cache_diagnostic_plan_v1'
        and plan['arms'] == list(ARMS) and plan['stages'] == list(STAGES)
        and plan['row_count'] == 1024 and plan['layers'] == [5, 0]
        and plan['kinds'] == ['qkv', 'gate_up'] and plan['full_model_loaded'] is False
        and plan['optimizer_steps'] == 0 and plan['policy_density_qualified'] is False,
        'Finite cache diagnostic scope differs')
    require(plan['resources'] == {'physical_GPU': 5, 'GPU_UUID': UUID, 'GPU_capability': [12, 0],
        'max_GPU_GiB': 8, 'max_allocator_GiB': 6, 'CPU_threads': 2, 'RAM_GiB': 16,
        'external_timeout_seconds': 180, 'worker_timeout_seconds': 160}, 'Exact bounded resource scope differs')
    stat = Path(plan['checkpoint']).stat()
    require([stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns] == plan['checkpoint_identity']['stat'],
        'Checkpoint stat changed; previous whole-file hash reuse invalid')
    prior_pin = plan['checkpoint_identity']['prior_receipt']
    prior = read(prior_pin['path'])
    require(sha(prior_pin['path']) == prior_pin['sha256']
        and prior['status'] == 'pass' and prior['model_modified'] is False
        and prior['model_path'] == plan['checkpoint']
        and prior['sha256'] == plan['checkpoint_identity']['retained_full_sha256']
        == '1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20'
        and [prior['current_file_identity'][key] for key in ('device', 'inode', 'size', 'mtime_ns')] == plan['checkpoint_identity']['stat'],
        'Historical whole-checkpoint identity reuse differs')
    import struct
    with Path(plan['checkpoint']).open('rb') as stream:
        size = struct.unpack('<Q', stream.read(8))[0]
        require(size == plan['checkpoint_identity']['header_bytes'] and size <= 1 << 20, 'Checkpoint header scope changed')
        raw = stream.read(size)
    require(hashlib.sha256(raw).hexdigest() == plan['checkpoint_identity']['header_sha256'], 'Checkpoint header changed')
    require(sha(plan['selected_rows']) == plan['selected_rows_sha256'], 'Retained learner rows changed')
    selected = read(plan['row_selection'])
    require(sha(plan['row_selection']) == plan['source_sha256'][plan['row_selection']]
        and selected['status'] == 'CPU_saved_learner_rows_selected' and selected['actor_input_tensors_captured'] is False,
        'Actual learner input provenance differs')
    return json.loads(raw), {value['key']: value for value in selected['groups']}


def fused_spec(native, header, layer, kind):
    prefix = f'model.language_model.layers.{layer}.'
    names = ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj') if kind == 'qkv' else ('mlp.gate_proj', 'mlp.up_proj')
    stems = tuple(prefix + name for name in names)
    if kind == 'qkv' and stems[2] + '.weight_packed' not in header:
        stems = (*stems[:2], stems[1])
    n = sum(header[stem + '.weight_packed']['shape'][0] for stem in stems)
    spec = native.make_native_marlin_spec(native.BASE, stems[0], (n, 5376))
    spec.update(group_stems=stems, group_shape=(n, 5376), output_slice=(0, n))
    return spec


def load_native(path, arm):
    spec = importlib.util.spec_from_file_location('_grpo31_cache_' + arm, path)
    native = importlib.util.module_from_spec(spec); spec.loader.exec_module(native)
    require(native._CPU_PREPARED_MIRROR_ENABLED is True and native._CPU_INPUT_LAYOUT_CACHE_ENABLED is False
        and native.cache_readout()['native_forward_calls'] == 0, 'Fresh native module defaults differ')
    if arm != 'mirror':
        native.disable_native_marlin_cpu_mirror()
    if arm == 'gpu_only_host_input':
        native.enable_native_marlin_cpu_input_layout_cache()
    return native


def tensor_sha(tensor):
    import torch
    cpu = tensor.detach().cpu().contiguous()
    view = memoryview(cpu.view(torch.uint8).numpy()).cast('B'); digest = hashlib.sha256()
    for start in range(0, len(view), 1 << 20):
        digest.update(view[start:start + (1 << 20)])
    return digest.hexdigest()


def timed(function):
    import torch
    torch.cuda.synchronize(); start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    began = time.monotonic(); start.record(); value = function(); stop.record(); stop.synchronize()
    return value, {'synchronized_wall_ms': (time.monotonic() - began) * 1000,
        'CUDA_event_ms': start.elapsed_time(stop)}


def run(plan, path, output):
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('160s diagnostic bound')))
    signal.alarm(160)
    require(plan['dispatch_admitted'] is True and plan['default_off'] is False, 'No root GPU diagnostic admission')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == UUID and len(os.sched_getaffinity(0)) == 2,
        'Exact queue GPU5/two-core inheritance required')
    for source, digest in plan['source_sha256'].items():
        require(sha(source) == digest, 'Sealed current source changed: ' + source)
    require(sha(__file__) == plan['worker_sha256'], 'Worker differs from frozen plan')
    require(plan['checkpoint_identity']['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        'Current boot identity differs')
    header, selected = prepare_contract(plan)
    require(not output.exists(), 'Fresh diagnostic output required'); output.mkdir(parents=True)
    write(output / 'executed-plan.json', plan)
    job = read(output.parent / 'job.json'); launch = read(output.parent / 'launch.json')
    require(job['gpus'] == [5] and job['kind'] == 'diagnostic' and job['diagnostic_timing'] is True
        and job['cpu_threads'] == job['worker_threads'] == 2 and job['max_ram_gib'] == 16
        and job['timeout_seconds'] == 180 and job['max_gpu_memory_mib'] == {'5': 8192}
        and job['environment'] == {} and job['source_sha256'] == dict(plan['source_sha256'], **{str(path): sha(path)})
        and launch['uuids'] == [UUID] and len(launch['cores']) == 2, 'Actual root queue reservation differs')
    import torch
    from safetensors.torch import save_file
    torch.set_num_threads(2); torch.cuda.set_device(0)
    require(torch.cuda.device_count() == 1 and list(torch.cuda.get_device_capability()) == [12, 0]
        and torch.__version__ == plan['torch_version'], 'Only frozen GPU5 SM120 Torch runtime is admitted')
    torch.cuda.set_per_process_memory_fraction(6 * 1024**3 / torch.cuda.get_device_properties().total_memory)
    torch.cuda.reset_peak_memory_stats()
    original = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    rows_file = torch.load(plan['selected_rows'], map_location='cpu', weights_only=True)
    control, controls, cases = {}, {}, []
    try:
        with torch.no_grad():
            for kind in plan['kinds']:
                key = '5.' + kind; rows = rows_file['groups'][key]
                require(rows.dtype == torch.bfloat16 and rows.ndim == 2 and rows.shape[1] == 5376
                    and 1 <= rows.shape[0] <= 4 and tensor_sha(rows) == selected[key]['selected_tensor_sha256']
                    and bool(torch.isfinite(rows).all()), 'Actual represented learner rows differ')
                indices = torch.arange(1024) % len(rows)
                inputs = rows[indices].reshape(1, 1024, 5376).contiguous().to('cuda')
                input_hash = tensor_sha(inputs)
                for arm in ARMS:
                    native = load_native(plan['native_source'], arm)
                    native_spec = fused_spec(native, header, 5, kind); other = fused_spec(native, header, 0, kind)
                    original_prepared = native._native_prepared; preparation_calls = []
                    def observed(spec, device):
                        before = native.cache_readout(); value, elapsed = timed(lambda: original_prepared(spec, device))
                        preparation_calls.append({'layer': spec['layer'], 'group_shape': list(spec['group_shape']),
                            'before': before, 'after': native.cache_readout(), **elapsed})
                        return value
                    native._native_prepared = observed
                    try:
                        for stage in STAGES:
                            transition = None
                            if stage == 'GPU_evicted': native.clear_native_marlin_gpu_cache()
                            elif stage == 'other_layer_then_return':
                                _, transition = timed(lambda: native._native_prepared(other, torch.device('cuda', 0)))
                            preparation_calls.clear(); before = native.cache_readout()
                            value, elapsed = timed(lambda: native._native_forward(inputs, native_spec))
                            require(bool(torch.isfinite(value).all()) and value.dtype == torch.bfloat16
                                and tuple(value.shape) == (1, 1024, native_spec['group_shape'][0]), 'Finite original native BF16 output differs')
                            cpu = value.cpu().contiguous(); digest = tensor_sha(cpu)
                            if arm == 'mirror' and stage == 'cold':
                                control[key] = cpu; controls[key] = {'output_sha256': digest, 'prepared': None}
                            require(torch.equal(cpu, control[key]) and digest == controls[key]['output_sha256'],
                                'Arithmetic-preserving cache arm/stage changed full native output bytes')
                            packed = original_prepared(native_spec, torch.device('cuda', 0))
                            hashes = [tensor_sha(tensor) for tensor in packed]
                            if controls[key]['prepared'] is None: controls[key]['prepared'] = hashes
                            require(hashes == controls[key]['prepared'], 'Prepared q/scales represented bytes differ')
                            cache = native.cache_readout()
                            require(cache['GPU_current_layer_bytes'] <= 306561024 and cache['CPU_prepared_bytes'] <= 306561024
                                and cache['CPU_input_layout_bytes'] <= 306561024, 'Original one-layer cache bounds violated')
                            if arm != 'mirror':require(cache['CPU_prepared_bytes'] == 0, 'gpu_only created a CPU prepared mirror')
                            cases.append({'kind': kind, 'arm': arm, 'stage': stage, 'input_shape': list(inputs.shape),
                                'input_stride': list(inputs.stride()), 'input_sha256': input_hash,
                                'group_stems': list(native_spec['group_stems']), 'group_shape': list(native_spec['group_shape']),
                                'full_output_shape': list(value.shape), 'full_output_sha256': digest,
                                'full_output_bytes_exact_to_default_cold': True, 'prepared_q_scales_sha256': hashes,
                                'preparation_subcalls': list(preparation_calls), 'transition_complete': transition,
                                'complete_forward': elapsed, 'cache_before': before, 'cache_after': cache,
                                'timing_scope': 'Synchronized diagnostic with nested preparation observer; inclusive wall/event spans cannot be added. Concurrent other-recipe host/PCIe activity may affect timings.'})
                            del value, cpu, packed
                    finally:
                        native._native_prepared = original_prepared; native.clear_native_marlin_caches()
                    del native
                del inputs
        proof = output / 'native-control.safetensors'; save_file(control, str(proof))
        result = {'schema': 'grpo31_current_marlin_cache_diagnostic_v1', 'status': 'CURRENT_SOURCE_CACHE_DIAGNOSTIC_COMPLETED',
            'plan_sha256': sha(path), 'worker_sha256': sha(__file__), 'physical_GPU': 5, 'UUID': UUID,
            'GPU_capability': [12, 0], 'source_sha256': plan['source_sha256'], 'cases': cases,
            'control_proof': {'path': str(proof), 'sha256': sha(proof), 'tensors': controls},
            'all24_full_output_and_prepared_bytes_exact': len(cases) == 24, 'diagnostic_timing': True,
            'full_model_loaded': False, 'optimizer_steps': 0, 'new_rollouts': 0, 'policy_density_qualified': False,
            'whole_cycle_measured': False, 'training_quality_qualified': False, 'performance_comparison_admitted': False,
            'automatic_promotion': False, 'hardware_limit_proven': False,
            'resources': {'wall_seconds': time.monotonic() - began, 'CPU_affinity': sorted(os.sched_getaffinity(0)),
                'torch_threads': torch.get_num_threads(), 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                'peak_allocated_GPU_bytes': torch.cuda.max_memory_allocated(), 'peak_reserved_GPU_bytes': torch.cuda.max_memory_reserved()},
            'input_scope': 'Retained genuine learner norm rows for saved segments0/13; repeated to M1024, no actor input or all-action density/full-model proof.',
            'next_decision': 'Use stage counts and diagnostic attribution to decide whether a current-source all-six original full-call cache regression is justified; never select GRPO recipe from component timing.'}
        require(result['resources']['peak_RSS_bytes'] <= 16 * 1024**3 and result['resources']['peak_allocated_GPU_bytes'] <= 6 * 1024**3,
            'Bounded diagnostic exceeded resources')
        write(output / 'result.json', result)
        print(json.dumps({'status': result['status'], 'cases': len(cases), 'resources': result['resources']}))
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = original
        signal.alarm(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'model_loads': 0, 'GPU_calls': 0, 'payload_reads': 0})); return
    require(args.plan and args.output, 'Explicit plan/output required')
    run(read(args.plan), args.plan.resolve(), args.output)


if __name__ == '__main__': main()
