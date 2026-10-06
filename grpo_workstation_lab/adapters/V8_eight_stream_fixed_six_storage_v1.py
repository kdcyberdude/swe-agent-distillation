"""Supplemental untimed storage census; reuse earned V3 math, never report speed."""
from types import FunctionType
import V8_eight_stream_fixed_six_calibration_v3 as predecessor

globals().update({name: value for name, value in vars(predecessor).items() if not name.startswith('__')})
IDENT = 'V8EIGHTSTREAMSIXSTORAGEV1'
UNIT = 'grpo-lab-v8eightstreamsixstoragev1.service'
PORT = 29840
REFERENCE = ROOT / 'grpo_workstation_lab/experiments/V8EIGHTSTREAMSIX8767V3'
CLOSED_SHA = 'd7feb18e483ab49fb8fba530e89deaf29b5a69daec08716f8da9d6ed92045118'
CONTRACT = {**predecessor.CONTRACT, 'order': ['four', 'eight'], 'warm_calls_per_case_per_mode': 0,
    'timed_calls_per_case': 0, 'untimed_profile_calls_per_case_per_mode': 0,
    'untimed_storage_calls_per_case_per_mode': 1, 'autograd_multithreading_enabled': False,
    'reference': 'V3 four_after full BF16 forward/dQ/dK/dV', 'profile_traces_created': 0,
    'new_tensor_files_created': 0, 'timings_discarded': True, 'speed_claim': False}
RESOURCE = {**predecessor.RESOURCE, 'ports': [PORT], 'timeout_seconds': 300, 'disk_output_quota_gib': .1}
for _name in ('memory_snapshot', 'execution_gate', 'child_command', 'wait_for_owner'):
    _function = getattr(predecessor, _name)
    globals()[_name] = FunctionType(_function.__code__, globals(), argdefs=_function.__defaults__)


def storage_call(torch, helpers, backend, count, case, values, dy, device):
    prior = torch.autograd.is_multithreading_enabled()
    with torch.autograd.set_multithreading_enabled(False):
        require(not torch.autograd.is_multithreading_enabled(), 'Supplemental backward must use the calling thread')
        with pending_storage_observer(torch, backend, count) as storage:
            actual, discarded_timing = helpers.measured(backend, case, values, dy, device)
    require(torch.autograd.is_multithreading_enabled() == prior, 'Original autograd thread policy must restore')
    peak = {key: discarded_timing[key] for key in ('peak_allocated_bytes', 'peak_reserved_bytes')}
    del discarded_timing  # Supplemental timings are never returned or used as performance evidence.
    require(max(peak.values()) <= 8 * GIB and storage['observed'], 'Actual diagnostic cap and full pending snapshot required')
    return actual, storage, peak


def reference_metadata(rank, case_name):
    closed = REFERENCE / 'root_actual_component_closed_v1.json'
    require(digest(closed) == CLOSED_SHA, 'Exact ROOT-closed V3 reference required')
    closure = json.loads(closed.read_text())
    row_path = REFERENCE / f'rank-{rank}.json'
    require(closure['status'] == 'pass' and closure['ranks'][rank] == {'path': str(row_path), 'sha256': digest(row_path)},
        'Exact original completed rank reference required')
    row = json.loads(row_path.read_text())
    require(row['physical_index'] == rank and row['strict_component_pass']
        and row['cases'][case_name]['strict_component_pass'], 'Original V3 raw gates must have passed')
    raw = row['cases'][case_name]['runs']['four_after']['raw_tensors']
    expected_path = REFERENCE / f'rank-{rank}' / case_name / 'four_after.safetensors'
    require(raw['path'] == str(expected_path) and digest(expected_path) == raw['sha256'], 'Saved original four-after raw bytes changed')
    return row['cases'][case_name]['input_sha256'], expected_path, raw


def worker(output, owner_path, manifest_path):
    rank = int(os.environ.get('RANK', '-1'))
    manifest, owner = execution_gate(output, owner_path, manifest_path, rank)
    import torch
    import kv_accumulator8767_BCB_component_v1 as helpers
    import gemma_V8_four_stable_streams_component_v1 as four
    import gemma_V8_eight_stable_streams_component_v1 as eight
    from safetensors.torch import load_file
    from torch.nn.attention import SDPBackend, sdpa_kernel
    require(torch.cuda.device_count() == 1, 'Exactly one mapped device per child required')
    torch.cuda.set_device(0)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    actual_identity = verify_physical_rank(rank, torch.cuda.get_device_properties(0))
    torch.distributed.init_process_group('gloo', timeout=timedelta(seconds=300))
    device = torch.device('cuda', 0)
    identity = {'rank': rank, 'physical_index': rank, 'GPU_uuid': actual_identity['uuid'],
        'pci_bus_id': actual_identity['pci_bus_id'], 'torch_properties_uuid': actual_identity['torch_properties_uuid'],
        'worker_pid': os.getpid(), 'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'main_pid': owner['main_pid'], 'main_start_ticks': owner['main_start_ticks'],
        'invocation_id': owner['invocation_id'], 'control_group': owner['control_group'],
        'manifest_sha256': digest(manifest_path), 'source_sha256': manifest['source_sha256']}
    new_json(output / f'rank-{rank}-started.json', {**identity, 'started': stamp()})
    observations = []
    try:
        with four.stream_scope(device), eight.stream_scope(device), sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            for case_name, case in CASES.items():
                hashes, reference_path, raw = reference_metadata(rank, case_name)
                reference = load_file(str(reference_path), device='cpu')
                require(set(reference) == set(LABELS) and all(value.dtype == torch.bfloat16
                    and list(value.shape) == shapes(case)[label] for label, value in reference.items()),
                    'Exact saved full BF16 reference geometry required')
                values, dy = helpers.previous.inputs(case, 32203)
                require(hashes == {label: helpers.shared.tensor_sha(value) for label, value in
                    zip(('Q', 'K', 'V', 'upstream'), (*values, dy))}, 'Original V3 shared inputs changed')
                for backend, count in ((four, 4), (eight, 8)):
                    torch.distributed.barrier()
                    actual, storage, peak = storage_call(torch, helpers, backend, count, case, values, dy, device)
                    torch.distributed.barrier()
                    checks = {label: helpers.byte_compare(reference[label], value) for label, value in zip(LABELS, actual)}
                    del actual
                    require(all(row['exact_equal'] and row['raw_bytes_exact'] for row in checks.values()),
                        'Supplemental outputs must equal original V3 four-after raw bytes')
                    observation = {'case': case_name, 'mode': count, 'storage': storage, 'GPU_peak': peak,
                        'checks_against_V3_four_after': checks, 'strict_bytes_pass': True,
                        'streams': check_streams(backend, count, 72), 'reference': raw,
                        'input_sha256': hashes, 'autograd_multithreading_enabled_during_call': False,
                        'actual_owned_memory': memory_snapshot(owner), 'speed_claim': False}
                    observations.append(observation)
                    new_json(output / f'rank-{rank}-{case_name}-{count}.json', observation)
                require(hashes == {label: helpers.shared.tensor_sha(value) for label, value in
                    zip(('Q', 'K', 'V', 'upstream'), (*values, dy))}, 'Supplemental inputs mutated')
                del reference, values, dy
                gc.collect()
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
        scopes = {str(count): check_streams(backend, count, 72, closed=True)
            for backend, count in ((four, 4), (eight, 8))}
        require(all(row['scope']['inner_calls'] == row['scope']['drained_calls'] == 144 for row in scopes.values()),
            'Only two supplemental full8767 calls per mode required')
        result = {**identity, 'kind': 'V8_eight_stream_fixed_six_storage_rank_result_v1',
            'observations': observations, 'closed_stream_scopes': scopes, 'strict_component_pass': True,
            'storage_observation_complete': True, 'timings_discarded': True, 'speed_claim': False,
            'optimizer_steps': 0, 'full_model_promotion_or_32k_qualification': False,
            'actual_owned_memory': memory_snapshot(owner), 'completed': stamp()}
        new_json(output / f'rank-{rank}.json', result)
        torch.distributed.barrier()
        return result
    except Exception:
        new_json(output / f'rank-{rank}-failed.json', {**identity, 'traceback': traceback.format_exc()})
        raise
    finally:
        torch.distributed.destroy_process_group()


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
        result = {'kind': 'V8_eight_stream_fixed_six_storage_CPU_plan_v1', 'CPU_dry_only': True,
            'id': IDENT, 'unit': UNIT, 'contract': CONTRACT, 'resource_request': RESOURCE, 'speed_claim': False}
        print(json.dumps(result, indent=2, sort_keys=True))
        return result
    require(args.port == PORT and args.output is not None and args.owner is not None and args.manifest is not None,
        'Exact fixed ROOT paths and port required')
    if args.worker:
        return worker(args.output, args.owner, args.manifest)
    wait_for_owner(args.output, args.owner)
    manifest, owner = execution_gate(args.output, args.owner, args.manifest)
    require(shutil.disk_usage(args.output).free >= 32 * GIB, 'Original32GiB disk headroom required')
    new_json(args.output / 'coordinator-started.json', {'started': stamp(), 'pid': os.getpid(), 'owner': owner})
    subprocess.run(child_command(args.output, args.owner, args.manifest),
        env={**os.environ, 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'}, check=True)
    rows = [json.loads((args.output / f'rank-{rank}.json').read_text()) for rank in range(6)]
    require(all(row['physical_index'] == rank and row['strict_component_pass']
        and row['storage_observation_complete'] and row['manifest_sha256'] == digest(args.manifest)
        and row['invocation_id'] == owner['invocation_id'] for rank, row in enumerate(rows))
        and len({(row['worker_pid'], row['worker_start_ticks']) for row in rows}) == 6,
        'All six distinct exact observed supplemental worker epochs required')
    size = sum(path.stat().st_size for path in args.output.rglob('*') if path.is_file())
    require(size <= .1 * GIB, 'Metadata-only diagnostic0.1GiB quota exceeded')
    result = {'kind': 'V8_eight_stream_fixed_six_storage_result_v1', 'strict_component_pass': True,
        'storage_observation_complete': True, 'rank_result_paths': [str(args.output / f'rank-{rank}.json') for rank in range(6)],
        'manifest_sha256': digest(args.manifest), 'main_pid': owner['main_pid'], 'main_start_ticks': owner['main_start_ticks'],
        'invocation_id': owner['invocation_id'], 'actual_owned_memory': memory_snapshot(owner),
        'artifact_bytes': size, 'optimizer_steps': 0, 'timings_discarded': True, 'speed_claim': False,
        'full_model_promotion_or_32k_qualification': False,
        'normal_thread_peak_reference': 'Earned V3 peak remains authoritative; this supplemental observer/thread policy can alter lifetimes.'}
    new_json(args.output / 'result.json', result)
    return result


if __name__ == '__main__':
    main()
