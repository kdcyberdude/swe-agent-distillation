"""Metadata-only closed-component comparison. Default dry; JSON on stdout only."""
import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path

G = Path(__file__).resolve().parents[1]
BASE = G / 'experiments/SHAREDFROZENASSIGNEDSIXPREP1'
CANDIDATE = G / 'experiments/SHAREDFROZENASSIGNEDSIXGPUDENSE1'
BASE_CLOSED_SHA = 'a28d0d7b0d6474e060239f3db404f46c2dd8485815434afb1da899ce6f5763d7'
PACKET = G / 'reports/ROOT_shared_frozen_assigned_six_GPU_dense_parent_v1_CPU_preparation.json'
PACKET_SHA = 'e354cc5649fd4afcd48b8931f881475ce94201699126552adbe6513bfd487767'
REVIEW = G / 'reports/shared_frozen_assigned_six_GPU_dense_v1_independent_source_review.json'
REVIEW_SHA = '9762f0a210e58587e895ca76874282fe9e6c55118a825acbb60d6628c7b15248'
FLAGS = ('all410_dense_and480_packed_original_hashes_exact', 'original_shapes_dtypes_strides_exact',
    'all_writer_epochs_gone', 'all_writable_aliases_released_before_seal', 'all_four_seals',
    'all_parent_readers_and_FDs_released', 'no_training_readers')
CLOCKS = ('overall_start', 'writers_launched', 'writers_joined', 'both_backings_sealed',
    'sealed_bytes_verified', 'backings_released')


def require(value, message):
    if not value: raise ValueError(message)


def checked(ref, path):
    path = Path(path).resolve()
    require(ref['path'] == str(path) and path.suffix == '.json' and path.is_file()
        and path.stat().st_size <= 8 * 2**20, 'Exact bounded existing JSON metadata required')
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == ref['sha256'], 'Metadata input hash differs')
    return json.loads(data)


def seconds(start, end):
    require(type(start) is int and type(end) is int and 0 <= start <= end, 'Ordered actual monotonic clock required')
    return (end - start) / 1e9


def closure_metadata(closed, owner, terminal, root):
    lease = closed['lease']; observation = terminal['terminal']
    require(closed['status'] == 'pass' and closed['GPU6_touched'] is False
        and closed['training_integration'] is False and lease['ended'] is True
        and lease['id'] == root.name and lease['artifact_root'] == str(root)
        and lease['unit'] == owner['unit'] and lease['main_pid_at_launch'] == str(owner['main_pid'])
        and lease['terminal_proof'] == closed['terminal']['path']
        and lease['terminal_proof_sha256'] == closed['terminal']['sha256'], 'Exact successful ended component lease required')
    require(terminal['owner'] == owner and observation['unit'] == owner['unit']
        and observation['state'] == 'inactive' and observation['main_pid'] == 0
        and observation['invocation_id'] in ('', owner['invocation_id'])
        and terminal['outcome'] == {'ExecMainStatus': '0', 'Result': 'success'}
        and terminal['selected_GPU_contexts_gone'] is True, 'Natural exact-owner terminal/context proof required')
    elapsed = (datetime.fromisoformat(lease['ended_utc']) - datetime.fromisoformat(lease['started_utc'])).total_seconds()
    charged = closed['fully_charged_controller_elapsed_seconds']
    require(elapsed > 0 and math.isfinite(charged) and charged >= elapsed, 'Actual positive fully charged elapsed required')
    return elapsed


def clock_intervals(result):
    clocks = result['clock']; values = [clocks[name]['monotonic_ns'] for name in CLOCKS]
    pieces = {a + '_to_' + b: seconds(x, y) for a, b, x, y in zip(CLOCKS, CLOCKS[1:], values, values[1:])}
    elapsed = seconds(values[0], values[-1])
    require(abs(elapsed - result['preparation_elapsed_seconds']) < 1e-9, 'Preparation timer must cover creation through backing release')
    return {'preparation_and_verification_seconds': elapsed, 'adjacent_clock_intervals_seconds': pieces}


def load_arm(root, closed_sha, candidate=False):
    closed_ref = {'path': str(root / 'root_actual_component_closed_v1.json'), 'sha256': closed_sha}
    closed = checked(closed_ref, root / 'root_actual_component_closed_v1.json')
    owner = checked(closed['owner'], root / 'parent_owned_v1.json')
    terminal = checked(closed['terminal'], root / 'root_actual_natural_terminal_v1.json')
    lease_elapsed = closure_metadata(closed, owner, terminal, root)
    manifest = checked(closed['manifest'], root / 'manifest.json')
    result = checked(closed['results'], root / 'result.json')
    require(manifest['id'] == root.name and result['owner'] == owner and result['manifest'] == closed['manifest']
        and result['source_sha256'] == manifest['source_sha256'] and result['ranks'] == closed['ranks']
        and result['status'] == 'pass' and all(result[key] is True for key in FLAGS)
        and result['optimizer_steps'] == 0 and result['training_integration'] is False
        and result['GPU6_touched'] is False and len(closed['ranks']) == 6, 'Exact source-bound standalone parity result required')
    expected_kind = 'shared_frozen_assigned_six_GPU_dense_preparation_result_v1' if candidate else 'shared_frozen_assigned_six_preparation_result_v1'
    require(result['kind'] == expected_kind, 'Exact actual parent-qualified component kind required')
    if candidate:
        packet = checked({'path': str(PACKET), 'sha256': PACKET_SHA}, PACKET)
        review = checked({'path': str(REVIEW), 'sha256': REVIEW_SHA}, REVIEW)
        require(manifest['diagnostic_source_packet'] == {'path': str(PACKET), 'sha256': PACKET_SHA}
            and manifest['diagnostic_source_review'] == {'path': str(REVIEW), 'sha256': REVIEW_SHA}
            and review['status'] == 'pass_CPU_source_scope_only' and review['independent_review'] is True
            and review['source_sha256'] == packet['source_sha256']
            and all(manifest['source_sha256'].get(k) == v for k, v in packet['source_sha256'].items()), 'Exact reviewed GPUdense source packet required')
        require(result['POSTSEAL_hash_threads'] == 6 and result['POSTSEAL_views_created_serially'] is True
            and result['POSTSEAL_views_released_and_holders_dropped'] is True
            and result['POSTSEAL_payload_copies'] is False and result['worker_copy_hash_payload_copies_retained'] is True,
            'Truthful new hashing/alias/copy provenance required')
    rows = [checked(ref, root / f'rank-{rank}.json') for rank, ref in enumerate(closed['ranks'])]
    reports = []
    for rank, row in enumerate(rows):
        row_kind = 'shared_frozen_assigned_six_GPU_dense_writer_result_v1' if candidate else 'shared_frozen_assigned_six_writer_result_v1'
        require(row['kind'] == row_kind and row['rank'] == row['physical_index'] == rank and row['status'] == 'pass'
            and row['owner'] == owner and row['manifest_sha256'] == closed['manifest']['sha256']
            and row['source_sha256'] == manifest['source_sha256'] and row['plan'] == result['plan']
            and row['optimizer_steps'] == 0 and row['allocator_backend'] == 'cudaMallocAsync'
            and row['CUDA_connection_environment_before_Torch'] == {'CUDA_DEVICE_MAX_CONNECTIONS': '8', 'CUDA_DEVICE_MAX_COPY_CONNECTIONS': '8'}
            and row['GPU_uuid'] == row['actual_GPU']['uuid'] == closed['lease']['gpu_uuids'][rank]
            and all(row[key] is True for key in ('original_bytes_equal', 'both_branches_joined',
                'caches_empty', 'mappings_closed', 'writable_aliases_released')), 'Every exact actual writer must pass and release')
        require(0 <= row['torch_peak_allocated_device_bytes'] <= 8 * 2**30
            and 0 <= row['torch_peak_reserved_device_bytes'] <= 8 * 2**30
            and all(value['free_bytes'] >= 2 * 2**30 for value in row['GPU_memory_stage_samples'].values()), 'Actual writer8GiB/reserve2 caps required')
        if candidate:
            require(row['dense_decompression_backend'] == 'original_PackedQuantizationCompressor_decompress_on_assigned_CUDA_then_BF16_blocking_D2H'
                and row['dense_weight_shape_device'] == 'cpu' and row['original_BF16_cast_and_blocking_D2H'] is True,
                'Actual GPUdense backend attestation required')
        clocks = row['clocks']
        reports.append({'rank': rank, 'GPU_type': 'RTX5090' if rank in (0, 1, 5) else 'RTX4090',
            'dense_branch_seconds': seconds(clocks['dense_start']['monotonic_ns'], clocks['dense_end']['monotonic_ns']),
            'packed_branch_seconds': seconds(clocks['packed_start']['monotonic_ns'], clocks['packed_end']['monotonic_ns']),
            'writer_total_seconds': seconds(clocks['overall_start']['monotonic_ns'], clocks['overall_end']['monotonic_ns']),
            'copy_hash_timings_seconds': {region: {key.removesuffix('_ns'): value / 1e9 for key, value in counters.items()}
                for region, counters in row['copy_hash_timings'].items()},
            'torch_peak_allocated_bytes': row['torch_peak_allocated_device_bytes'],
            'torch_peak_reserved_bytes': row['torch_peak_reserved_device_bytes']})
    host = result['owned_host_memory']
    require(host['peak_bytes'] <= 160 * 2**30 and host['max_bytes'] == 192 * 2**30, 'Actual owner160+32GiB cap required')
    samples = result['card_memory_samples']
    require(samples and all(set(row['card_used_bytes']) == set(map(str, range(6))) for row in samples), 'Actual all6 card sample metadata required')
    sampled_peaks = [max(row['card_used_bytes'][str(rank)] for row in samples) for rank in range(6)]
    require(all(0 <= peak <= 9 * 2**30 for peak in sampled_peaks), 'Actual sparse9GiB card sample cap required')
    times = clock_intervals(result)
    return {'closed': closed, 'result': result, 'rows': rows,
        'report': {**times, 'fully_charged_controller_seconds': closed['fully_charged_controller_elapsed_seconds'],
            'lease_elapsed_seconds': lease_elapsed, 'reserved_card_hours': 6 * lease_elapsed / 3600,
            'reserved_card_hours_each_GPU_type': 3 * lease_elapsed / 3600,
            'owned_host_memory': host, 'sampled_not_continuous_card_peaks_bytes': sampled_peaks,
            'card_sample_count': len(samples),
            'ranks': reports, 'evidence': closed_ref}}


def compare(base, candidate):
    old, new = base['result'], candidate['result']
    require(old['plan'] == new['plan'] and old['expected_build_receipts'] == new['expected_build_receipts'],
        'Same original plan and actual parent-qualified byte-receipt bindings required')
    require(all(a['assigned_layers'] == b['assigned_layers'] and a['plan'] == b['plan']
        for a, b in zip(base['rows'], candidate['rows'])), 'Same actual parent-qualified writer assignments required')
    metrics = ('preparation_and_verification_seconds', 'fully_charged_controller_seconds')
    return {'kind': 'ROOT_shared_frozen_GPU_dense_component_actual_cost_v1', 'status': 'pass_closed_metadata_comparison',
        'parent_qualified_all890_original_bytes_and_layouts': True, 'baseline': base['report'], 'candidate': candidate['report'],
        'same_scope_component_elapsed_reduction_percent': {key: 100 * (1 - candidate['report'][key] / base['report'][key]) for key in metrics},
        'scope': 'Standalone preparation component only; GPUdense and threadedPOSTSEAL changed jointly.',
        'limits': ['Branch counters overlap and cannot be summed into critical path; CUDA decompression counter is CPU submission, blockingD2H includes wait.',
            'Parity is qualified by the source-bound actual parent; this reader does not access or recompute the saved tensor hash/descriptor inventory.',
            'Reservation card-hours are not active kernel time. No energy meter, MFU, training speed, physical ceiling or promotion claim.',
            'Device samples are sparse; cgroup peak and Torch peaks have their recorded owner scopes.'],
        'training_integration': False, 'production_admission': False, 'qualification_claimed_for_training': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--closed-sha')
    args = parser.parse_args(argv)
    if not args.execute:
        return {'status': 'CPU_dry_only', 'candidate_closed_path': str(CANDIDATE / 'root_actual_component_closed_v1.json'),
            'baseline_preparation_seconds': 102.267893519, 'baseline_fully_charged_controller_seconds': 107.46262748,
            'actual_readout_pending': True, 'GPU_actions': 0, 'metadata_inputs_opened': 0, 'output_files_created': 0}
    require(args.closed_sha and len(args.closed_sha) == 64, 'Actual new naturally closed proof SHA required')
    base = load_arm(BASE, BASE_CLOSED_SHA)
    require(base['report']['preparation_and_verification_seconds'] == 102.267893519
        and base['report']['fully_charged_controller_seconds'] == 107.46262748, 'Original baseline timer scopes changed')
    return compare(base, load_arm(CANDIDATE, args.closed_sha, candidate=True))


if __name__ == '__main__': print(json.dumps(main(), indent=2, sort_keys=True))
