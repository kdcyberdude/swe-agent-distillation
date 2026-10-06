"""ROOT-owned fixed-six 4/8/4 attention diagnostic; default CPU-dry, no model."""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
IDENT = 'V8EIGHTSTREAMSIX8767V1'
UNIT = 'grpo-lab-v8eightstreamsix8767v1.service'
PORT = 29840
GIB = 2**30
ORDER = ('four_before', 'eight', 'four_after')
LABELS = ('forward', 'dQ', 'dK', 'dV')
CASES = {
    'global': {'length': 8767, 'dimension': 512, 'query_heads': 32, 'kv_heads': 4, 'window': None},
    'local': {'length': 8767, 'dimension': 256, 'query_heads': 32, 'kv_heads': 16, 'window': 1024},
}
CONTRACT = {'cases': CASES, 'order': list(ORDER), 'input_seed': 32203, 'warm_length': 33,
    'warm_seed': 32100, 'warm_calls_per_case_per_mode': 1, 'timed_calls_per_case': 3,
    'untimed_profile_calls_per_case_per_mode': 1, 'query_chunk': 1024, 'head_chunk': 4,
    'dtype': 'bfloat16', 'forced_SDPA': 'EFFICIENT_ATTENTION',
    'deterministic_algorithms': True, 'deterministic_warn_only': False,
    'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'allow_tf32': False,
    'allow_bf16_reduced_precision_reduction': False, 'allow_fp16_reduced_precision_reduction': False,
    'raw_bytes_exact_required': True, 'optimizer_steps': 0, 'full_model_loaded': False,
    'profile_record_shapes': False, 'profile_memory': False, 'profile_stacks': False,
    'CPU_Gloo_barriers_excluded_from_speed_timers': True,
    'diagnostic_torch_reserved_bytes': 8 * GIB, 'old_capacity_gate_bytes': 4 * GIB,
    'trace_cap_bytes': 64 * 2**20, 'summary_cap_bytes': 8 * 2**20}
RESOURCE = {'physical_gpu_indices': list(range(6)), 'ports': [PORT], 'cpu_threads': 24,
    'host_ram_peak_gib_estimate': 48, 'host_ram_reserve_gib': 16,
    'per_gpu_peak_vram_gib_estimate': 9, 'per_gpu_peak_vram_gib_estimate_by_index': [9] * 6,
    'per_gpu_reserve_gib': 2, 'timeout_seconds': 900, 'timeout_stop_seconds': 90,
    'docker_slots': 0, 'disk_output_quota_gib': 24, 'disk_free_min_gib': 32}
UUIDS = ('GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4', 'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67',
    'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445', 'GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7',
    'GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c', 'GPU-1738707b-dfa6-96df-839a-a291d4272011')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 2**20), b''):
            value.update(chunk)
    return value.hexdigest()


def new_json(path, value):
    with Path(path).open('x') as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write('\n')


def stamp():
    return {'UTC': datetime.now(timezone.utc).isoformat(), 'time_ns': time.time_ns(),
        'monotonic_ns': time.monotonic_ns()}


def shapes(case):
    s, d, q, kv = (case[key] for key in ('length', 'dimension', 'query_heads', 'kv_heads'))
    return {'forward': [1, s, q, d], 'dQ': [1, q, s, d],
        'dK': [1, kv, s, d], 'dV': [1, kv, s, d]}


def memory_snapshot(owner):
    directory = Path('/sys/fs/cgroup') / owner['control_group'].lstrip('/')
    row = {'cgroup': str(directory), **{key + '_bytes': int((directory / ('memory.' + name)).read_text())
        for key, name in (('current', 'current'), ('peak', 'peak'), ('max', 'max'))}}
    require(Path('/proc/self/cgroup').read_text().strip() == '0::' + owner['control_group']
        and os.environ.get('INVOCATION_ID') == owner['invocation_id'], 'Owned component epoch changed')
    require(row['max_bytes'] == 64 * GIB and 0 <= row['current_bytes'] <= row['peak_bytes'] <= 48 * GIB,
        'Whole-owner diagnostic48GiB peak /64GiB hard cap required')
    return row


def execution_gate(output, owner_path, manifest_path, rank=None):
    require('torch' not in sys.modules, 'Fresh pre-Torch entry required')
    require(os.environ.get('QAT_LAB_GPU_LEASE') == '1'
        and os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID'
        and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8', 'ROOT lease and COMMON environment required')
    require(output.is_absolute() and output.name == IDENT
        and owner_path == output / 'parent_owned_v1.json' and manifest_path == output / 'manifest.json',
        'Exact fixed ROOT output/owner/manifest paths required')
    manifest = json.loads(manifest_path.read_text())
    require(manifest['id'] == IDENT and manifest['unit'] == UNIT and manifest['component_contract'] == CONTRACT
        and manifest['resource_request'] == {**RESOURCE, 'artifact_root': str(output), 'gpu_uuids': list(UUIDS)},
        'Exact fixed-six component and diagnostic resource contract required')
    source_map = manifest['source_sha256']
    own = str(Path(__file__).resolve().relative_to(ROOT))
    require(source_map.get(own) == digest(__file__), 'Actual worker source must be pinned')
    for relative, expected in source_map.items():
        path = Path(relative)
        if not path.is_absolute():
            path = ROOT / path
        require(path.is_relative_to(ROOT) and digest(path) == expected, 'Pinned source changed: ' + relative)
    admission = json.loads((output / 'parent_admission_v1.json').read_text())
    require(admission['root_authorized_once'] is True and admission['manifest_sha256'] == digest(manifest_path)
        and admission['all_selected_GPUs_released_before_launch'] is True,
        'ROOT exact manifest admission and pre-GPU release witness required')
    owner = json.loads(owner_path.read_text())
    require(owner['unit'] == UNIT and owner['invocation_id'] == os.environ.get('INVOCATION_ID'), 'Exact unit epoch required')
    proc = Path('/proc') / str(owner['main_pid'])
    require(int((proc / 'stat').read_text().rsplit(')', 1)[1].split()[19]) == owner['main_start_ticks']
        and (proc / 'cgroup').read_text().strip() == '0::' + owner['control_group']
        and (proc / 'cmdline').read_bytes().rstrip(b'\0').decode().split('\0') == owner['cmdline']
        and owner['cmdline'] in owner['allowed_cmdlines'], 'Exact live Main PID/start/cgroup/command required')
    memory_snapshot(owner)
    if rank is None:
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '0,1,2,3,4,5', 'Exactly physical GPUs0..5 required')
    else:
        require(rank in range(6) and os.environ.get('WORLD_SIZE') == '6'
            and os.environ.get('LOCAL_RANK') == str(rank), 'Exactly six one-host ranks required')
        os.environ['CUDA_VISIBLE_DEVICES'] = str(rank)  # Before every Torch or CUDA import.
    return manifest, owner


def check_streams(backend, count, expected_calls, closed=False):
    readout, scope = backend.backward_readout(), backend.scope_readout()
    require(readout['mode'] == ('four' if count == 4 else 'eight') + '_stable_streams_original_inner_calls'
        and readout['calls'] == readout['drained_calls'] == expected_calls
        and readout['max_pending_calls'] == count and readout['original_CPU_add_order'] is True,
        'Original traversal and ordered complete drains required')
    require(len(set(scope['stream_handles'])) == count
        and scope['inner_calls'] == scope['drained_calls'], 'Stable stream identities and complete drains required')
    require(scope['closed'] == scope['state_cleared'] == closed
        and (not closed or scope['all_streams_fenced'] and all(scope['fenced_streams'])),
        'Stable stream scope lifetime differs')
    return {'backward': readout, 'scope': scope}


@contextmanager
def pending_storage_observer(torch, backend, count):
    """One untimed first-full-queue metadata snapshot; never retain tensor objects."""
    snapshot = {'observed': False, 'queue_depth': count,
        'limits': 'Pending packet tensors only; excludes saved inputs outside these views, allocator cache, kernel workspace and profiler. Not a physical memory upper bound.'}
    prior = sys.getprofile()
    filename = str(Path(backend.__file__).resolve())

    def observe(frame, event, arg):
        if snapshot['observed'] or event != 'call' or frame.f_code.co_name != 'drain' \
                or str(Path(frame.f_code.co_filename).resolve()) != filename:
            return
        pending = frame.f_back.f_locals.get('pending')
        if not isinstance(pending, list) or len(pending) != count:
            return
        views, storages = [], {}

        def walk(value):
            if isinstance(value, torch.Tensor):
                storage = value.untyped_storage()
                pointer, nbytes, device = storage.data_ptr(), storage.nbytes(), str(value.device)
                views.append({'shape': list(value.shape), 'stride': list(value.stride()),
                    'storage_offset': value.storage_offset(), 'device': device, 'dtype': str(value.dtype),
                    'data_ptr': pointer, 'storage_nbytes': nbytes})
                storages[(device, pointer)] = {'device': device, 'data_ptr': pointer, 'nbytes': nbytes}
            elif isinstance(value, (list, tuple)):
                for item in value:
                    walk(item)

        walk(pending)
        snapshot.update({'observed': True, 'pending_packets': len(pending), 'tensor_views': views,
            'distinct_storages': list(storages.values()),
            'distinct_observed_CUDA_storage_nbytes': sum(row['nbytes'] for row in storages.values()
                if row['device'].startswith('cuda'))})

    sys.setprofile(observe)
    try:
        yield snapshot
    finally:
        sys.setprofile(prior)


def profile_replay(torch, helpers, backend, count, case, values, dy, device, reference, directory, owner):
    from torch.profiler import ProfilerActivity, profile, record_function
    trace, summary = directory / f'profile-{count}.json', directory / f'operators-{count}.json'
    require(not trace.exists() and not summary.exists(), 'Create-only profile artifacts required')
    torch.distributed.barrier()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False,
            with_stack=False, profile_memory=False, with_flops=False) as recording:
        name = f'V8_{directory.name}_{count}_streams_FW_BWD_UNTIMED'
        with pending_storage_observer(torch, backend, count) as storage, \
                record_function(name), torch.cuda.nvtx.range(name):
            actual, discarded_timing = helpers.measured(backend, case, values, dy, device)
    torch.distributed.barrier()
    require(max(discarded_timing['peak_allocated_bytes'], discarded_timing['peak_reserved_bytes']) <= 8 * GIB,
        'Untimed trace exceeded diagnostic8GiB Torch cap')
    peak = {key: discarded_timing[key] for key in ('peak_allocated_bytes', 'peak_reserved_bytes')}
    del discarded_timing  # No profile duration is part of B/C/B timing.
    checks = {label: helpers.byte_compare(reference[label], value) for label, value in zip(LABELS, actual)}
    del actual
    streams = check_streams(backend, count, 72)
    operators = [{'operator': event.key, 'count': event.count,
        'self_cpu_us': event.self_cpu_time_total, 'cpu_total_us': event.cpu_time_total,
        'self_device_us': event.self_device_time_total, 'device_total_us': event.device_time_total}
        for event in recording.key_averages()]
    recording.export_chrome_trace(str(trace))
    require(trace.stat().st_size <= CONTRACT['trace_cap_bytes'], 'Trace exceeded64MiB')
    events = json.loads(trace.read_text())['traceEvents']
    kernels = [{'symbol': event.get('name'), 'timestamp_us': event.get('ts'), 'duration_us': event.get('dur'),
        'launch_metadata': event.get('args', {})} for event in events if event.get('cat') == 'kernel']
    require(kernels, 'Actual CUDA kernel symbols/launch spans required')
    categories = {cat: sum(event.get('cat') == cat for event in events)
        for cat in ('kernel', 'gpu_memcpy', 'gpu_memset', 'cpu_op', 'cuda_runtime')}
    del events
    new_json(summary, {'kind': 'V8_fixed_six_untimed_operator_summary_v1', 'mode': count,
        'source_bound_shapes': shapes(case), 'case': case, 'head_chunk': 4, 'query_chunk': 1024,
        'tail_query_chunk': 575, 'dtype': 'bfloat16', 'record_shapes': False,
        'timing_excluded_from_BCB': True, 'operators': operators, 'kernels': kernels,
        'retained_pending_storage_snapshot': storage,
        'chrome_event_counts': categories,
        'drain_boundary_evidence': 'Trace CUDA eventSynchronize, CPU copy_/to/_to_copy/add_ and gpu_memcpy spans; no extra arithmetic hooks.',
        'limits': 'Nested spans overlap; no inferred PCIe bytes, useful-SM percentage, NCCL or full-cycle attribution.'})
    require(summary.stat().st_size <= CONTRACT['summary_cap_bytes'], 'Summary exceeded8MiB')
    del recording
    return {'strict_bytes_pass': all(x['exact_equal'] and x['raw_bytes_exact'] for x in checks.values()),
        'checks_against_four_after': checks, 'streams': streams, 'GPU_peak': peak,
        'within_original4GiB_gate': max(peak.values()) <= 4 * GIB, 'timing_excluded_from_BCB': True,
        'trace': {'path': str(trace), 'sha256': digest(trace), 'bytes': trace.stat().st_size},
        'operator_summary': {'path': str(summary), 'sha256': digest(summary), 'bytes': summary.stat().st_size},
        'actual_owned_memory': memory_snapshot(owner), 'retained_pending_storage_snapshot': storage}


def worker(output, owner_path, manifest_path):
    rank = int(os.environ.get('RANK', '-1'))
    manifest, owner = execution_gate(output, owner_path, manifest_path, rank)
    import torch
    import kv_accumulator8767_BCB_component_v1 as helpers
    import gemma_V8_four_stable_streams_component_v1 as four
    import gemma_V8_eight_stable_streams_component_v1 as eight
    from safetensors.torch import save_file
    from torch.nn.attention import SDPBackend, sdpa_kernel
    require(four._FourStreamBackward.forward is eight._EightStreamBackward.forward
        is four.original._ReleasedInputsBackward.forward
        and four.QUERY_CHUNK == eight.QUERY_CHUNK == 1024
        and four.BACKWARD_QUERY_HEAD_CHUNK == eight.BACKWARD_QUERY_HEAD_CHUNK == 4,
        'Original V8 forward and fixed head4/query1024 required')
    require(torch.cuda.device_count() == 1, 'Exactly one mapped CUDA device per child required')
    torch.cuda.set_device(0)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    props = torch.cuda.get_device_properties(0)
    require(str(props.uuid) == UUIDS[rank] and props.name == ('NVIDIA GeForce RTX 5090' if rank in (0, 1, 5)
        else 'NVIDIA GeForce RTX 4090'), 'Actual physical GPU identity differs')
    torch.distributed.init_process_group('gloo', timeout=timedelta(seconds=900))
    device = torch.device('cuda', 0)
    directory = output / f'rank-{rank}'
    directory.mkdir(exist_ok=False)
    identity = {'rank': rank, 'physical_index': rank, 'GPU_name': props.name, 'GPU_uuid': str(props.uuid),
        'worker_pid': os.getpid(), 'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'main_pid': owner['main_pid'], 'main_start_ticks': owner['main_start_ticks'],
        'invocation_id': owner['invocation_id'], 'control_group': owner['control_group'],
        'manifest_sha256': digest(manifest_path), 'source_sha256': manifest['source_sha256']}
    new_json(output / f'rank-{rank}-started.json', {**identity, 'started': stamp()})
    cases = {}
    try:
        with four.stream_scope(device), eight.stream_scope(device), sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            for case_name, case in CASES.items():
                target = directory / case_name
                target.mkdir()
                warm_values, warm_dy = helpers.previous.inputs({**case, 'length': 33}, 32100)
                for backend in (four, eight):
                    torch.distributed.barrier()
                    actual, timing = helpers.measured(backend, {**case, 'length': 33}, warm_values, warm_dy, device)
                    torch.distributed.barrier()
                    require(max(timing['peak_allocated_bytes'], timing['peak_reserved_bytes']) <= 8 * GIB, 'Warmup cap exceeded')
                    del actual, timing
                del warm_values, warm_dy
                values, dy = helpers.previous.inputs(case, 32203)
                hashes = {label: helpers.shared.tensor_sha(value) for label, value in zip(('Q', 'K', 'V', 'upstream'), (*values, dy))}
                saved, runs = {}, {}
                for phase, backend, count in zip(ORDER, (four, eight, four), (4, 8, 4)):
                    torch.distributed.barrier()
                    started = stamp()
                    actual, timing = helpers.measured(backend, case, values, dy, device)
                    ended = stamp()
                    torch.distributed.barrier()
                    require(max(timing['peak_allocated_bytes'], timing['peak_reserved_bytes']) <= 8 * GIB, 'Timed diagnostic8GiB cap exceeded')
                    saved[phase] = {label: value.detach().cpu().contiguous() for label, value in zip(LABELS, actual)}
                    del actual
                    require(all(value.dtype == torch.bfloat16 and list(value.shape) == shapes(case)[label]
                        for label, value in saved[phase].items()), 'Original full BF16 shape/dtype required')
                    raw = target / f'{phase}.safetensors'
                    require(not raw.exists(), 'Create-only raw component results required')
                    save_file(saved[phase], str(raw))
                    runs[phase] = {'timing': timing, 'start': started, 'end': ended, 'streams': check_streams(backend, count, 72),
                        'within_original4GiB_gate': max(timing['peak_allocated_bytes'], timing['peak_reserved_bytes']) <= 4 * GIB,
                        'raw_tensors': {'path': str(raw), 'sha256': digest(raw), 'bytes': raw.stat().st_size},
                        'tensor_sha256': {label: helpers.shared.tensor_sha(value) for label, value in saved[phase].items()},
                        'actual_owned_memory': memory_snapshot(owner)}
                    new_json(target / f'{phase}-phase.json', runs[phase])
                checks = {phase: {label: helpers.byte_compare(saved['four_before'][label], saved[phase][label])
                    for label in LABELS} for phase in ('eight', 'four_after')}
                profiles = {str(count): profile_replay(torch, helpers, backend, count, case, values, dy, device,
                    saved['four_after'], target, owner) for backend, count in ((four, 4), (eight, 8))}
                require(hashes == {label: helpers.shared.tensor_sha(value) for label, value in
                    zip(('Q', 'K', 'V', 'upstream'), (*values, dy))}, 'Shared component inputs mutated')
                passed = all(row['exact_equal'] and row['raw_bytes_exact'] for pair in checks.values() for row in pair.values())
                passed = passed and all(row['strict_bytes_pass'] for row in profiles.values())
                cases[case_name] = {'case': case, 'input_sha256': hashes, 'runs': runs, 'checks': checks,
                    'profiles': profiles, 'strict_component_pass': passed}
                new_json(target / 'result.json', cases[case_name])
                del values, dy, saved
                gc.collect()
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
                memory_snapshot(owner)
        closed_scopes = {'four': check_streams(four, 4, 72, closed=True),
            'eight': check_streams(eight, 8, 72, closed=True)}
        require(closed_scopes['four']['scope']['inner_calls'] == 448
            and closed_scopes['eight']['scope']['inner_calls'] == 304,
            'Exactly warm33 and five full8767 calls per case required')
        result = {**identity, 'kind': 'V8_eight_stream_fixed_six_rank_result_v1', 'cases': cases,
            'closed_stream_scopes': closed_scopes,
            'strict_component_pass': all(row['strict_component_pass'] for row in cases.values()),
            'optimizer_steps': 0, 'full_model_loaded': False, 'full_model_promotion_or_32k_qualification': False,
            'actual_owned_memory': memory_snapshot(owner), 'completed': stamp()}
        new_json(output / f'rank-{rank}.json', result)
        torch.distributed.barrier()
        require(result['strict_component_pass'], 'Strict raw component comparison failed')
        return result
    except Exception:
        new_json(output / f'rank-{rank}-failed.json', {**identity, 'traceback': traceback.format_exc(), 'failed': stamp()})
        raise
    finally:
        torch.distributed.destroy_process_group()


def child_command(output, owner, manifest):
    return [sys.executable, '-m', 'torch.distributed.run', '--nnodes=1', '--nproc-per-node=6', '--max-restarts=0',
        '--master-addr=127.0.0.1', f'--master-port={PORT}', str(Path(__file__).resolve()), '--execute', '--worker',
        '--output', str(output), '--owner', str(owner), '--manifest', str(manifest), '--port', str(PORT)]


def wait_for_owner(output, owner_path):
    require('torch' not in sys.modules and output.is_absolute() and output.name == IDENT
        and owner_path == output / 'parent_owned_v1.json', 'Exact pre-Torch owner publication path required')
    deadline = time.monotonic() + 30
    while not owner_path.exists() and time.monotonic() < deadline:
        time.sleep(.05)
    require(owner_path.exists(), 'ROOT owner was not published within30s; no GPU admission')


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--owner', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--port', type=int, default=PORT)
    args = parser.parse_args(argv)
    if not args.execute:
        result = {'kind': 'V8_eight_stream_fixed_six_CPU_plan_v1', 'CPU_dry_only': True,
            'id': IDENT, 'unit': UNIT, 'contract': CONTRACT, 'resource_request': RESOURCE,
            'runtime_admission': False, 'whole_model_or_32k_qualified': False}
        print(json.dumps(result, indent=2, sort_keys=True))
        return result
    require(args.port == PORT and args.output is not None and args.owner is not None and args.manifest is not None,
        'Fixed ROOT paths and port required')
    if args.worker:
        return worker(args.output, args.owner, args.manifest)
    wait_for_owner(args.output, args.owner)
    manifest, owner = execution_gate(args.output, args.owner, args.manifest)
    require(shutil.disk_usage(args.output).free >= 32 * GIB, 'Original minimum32GiB disk headroom required')
    new_json(args.output / 'coordinator-started.json', {'started': stamp(), 'pid': os.getpid(),
        'manifest_sha256': digest(args.manifest), 'owner': owner})
    env = {**os.environ, 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'}
    subprocess.run(child_command(args.output, args.owner, args.manifest), env=env, check=True)
    rows = [json.loads((args.output / f'rank-{rank}.json').read_text()) for rank in range(6)]
    require([row['physical_index'] for row in rows] == list(range(6)) and all(row['strict_component_pass']
        and row['manifest_sha256'] == digest(args.manifest) and row['invocation_id'] == owner['invocation_id'] for row in rows),
        'All six exact owned component results required')
    require(len({(row['worker_pid'], row['worker_start_ticks']) for row in rows}) == 6,
        'Six distinct fresh worker epochs required')
    artifacts = sum(path.stat().st_size for path in args.output.rglob('*') if path.is_file())
    require(artifacts <= 24 * GIB, 'Whole-owner artifact quota exceeded24GiB')
    result = {'kind': 'V8_eight_stream_fixed_six_component_result_v1', 'strict_component_pass': True,
        'rank_result_paths': [str(args.output / f'rank-{rank}.json') for rank in range(6)],
        'manifest_sha256': digest(args.manifest), 'main_pid': owner['main_pid'],
        'main_start_ticks': owner['main_start_ticks'], 'invocation_id': owner['invocation_id'],
        'actual_owned_memory': memory_snapshot(owner), 'artifact_bytes': artifacts, 'completed': stamp(),
        'optimizer_steps': 0, 'full_model_loaded': False, 'full_model_promotion_or_32k_qualification': False,
        'original4GiB_capacity_must_be_checked_separately': True, 'full_cycle_speed_qualified': False}
    new_json(args.output / 'result.json', result)
    return result


if __name__ == '__main__':
    main()
