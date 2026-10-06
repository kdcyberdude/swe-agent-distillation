"""Read only closed component metadata and <=8MiB operator summaries; CPU dry by default."""
import argparse
import hashlib
import json
import math
from pathlib import Path

G = Path(__file__).resolve().parents[1]
OLD = G / 'experiments/V8EIGHTSTREAMSIXASYNCV1'
NEW = G / 'experiments/V8THIRTYTWOSTREAMSIXASYNCV1'
PACKET = G / 'reports/V8_thirtytwo_stream_fixed_six_async_v1_CPU_preparation.json'
PACKET_SHA = 'd54b796d9f4271833b5a4fb0f1a72c4559a0d8c2b347b176a3117769a816d10b'
OLD_CLOSED_SHA = 'abfaac78cd8968c7c1eade59a3953225afd46ac8e510f4bd62a4c3acaa9f8eb8'
PREDICATE = ('fmha_cutlassB_f32_aligned_',
    'AttentionBackwardKernel<cutlass::arch::Sm80, float,')


def checked(spec, cap=2**20):
    path = Path(spec['path'])
    if path.stat().st_size > cap: raise ValueError('Bounded metadata only: ' + str(path))
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != spec['sha256']: raise ValueError('Immutable metadata hash changed')
    return json.loads(data)


def census(summary):
    selected = [k for k in summary['kernels'] if k['symbol'].startswith(PREDICATE[0]) and PREDICATE[1] in k['symbol']]
    if len(selected) != 72: raise ValueError('Exactly72 original inner FP32 backward kernels required')
    events, symbols, streams, grids, blocks = {}, set(), set(), set(), set()
    for kernel in selected:
        start, duration = float(kernel['timestamp_us']), float(kernel['duration_us'])
        if not math.isfinite(start) or not math.isfinite(duration) or duration <= 0:
            raise ValueError('Positive finite actual CUDA activity interval required')
        meta = kernel['launch_metadata']; grid, block = tuple(meta['grid']), tuple(meta['block'])
        if grid != (1, 4, 1): raise ValueError('Original deterministic B1/head4/split1 grid required')
        ctAs = math.prod(grid)
        for stamp, count, ctas in ((start, 1, ctAs), (start+duration, -1, -ctAs)):
            row = events.setdefault(stamp, [0, 0]); row[0] += count; row[1] += ctas
        symbols.add(kernel['symbol']); streams.add(meta['stream']); grids.add(grid); blocks.add(block)
    active = requested = maximum = max_requested = 0
    union = integral = requested_integral = 0.0
    previous = min(events)
    histogram = {}
    for stamp, delta in sorted(events.items()):
        seconds = stamp-previous
        if active:
            union += seconds; integral += active*seconds; requested_integral += requested*seconds
            histogram[active] = histogram.get(active, 0.0)+seconds
        active += delta[0]; requested += delta[1]
        if active < 0 or requested < 0: raise ValueError('Malformed interval sweep')
        maximum = max(maximum, active); max_requested = max(max_requested, requested)
        previous = stamp
    if active or requested: raise ValueError('Unclosed activity intervals')
    span = max(events)-min(events); summed = sum(k['duration_us'] for k in selected)
    if not math.isclose(integral, summed, rel_tol=1e-8, abs_tol=.02): raise ValueError('Interval integral mismatch')
    return {'selected_backward_kernel_count': len(selected), 'symbols': sorted(symbols),
        'grids': sorted(grids), 'blocks': sorted(blocks), 'distinct_stream_count': len(streams),
        'CUDA_activity_first_start_to_last_end_us': span, 'SUM_kernel_duration_us': summed,
        'union_of_selected_CUDA_kernel_activity_us': union,
        'max_reported_kernel_activity_overlap': maximum,
        'time_weighted_activity_overlap_over_union': summed/union,
        'time_weighted_activity_overlap_over_span': summed/span,
        'selected_activity_union_fraction_of_span': union/span,
        'overlap_histogram_us': histogram, 'maximum_sum_of_in_flight_requested_grid_CTAs': max_requested,
        'mean_requested_grid_CTAs_over_activity_union': requested_integral/union,
        'scope': 'Reported CUDA kernel activity intervals and requested grids; not resident/active CTAs, SM occupancy, MFU, physical instructions or timed B/C/B speed'}


def run(closed_sha):
    packet = checked({'path': str(PACKET), 'sha256': PACKET_SHA})
    old = checked({'path': str(OLD/'root_actual_component_closed_v1.json'), 'sha256': OLD_CLOSED_SHA})
    new = checked({'path': str(NEW/'root_actual_component_closed_v1.json'), 'sha256': closed_sha})
    for closure in (old, new):
        if closure['status'] != 'pass' or closure['lease']['ended'] is not True or len(closure['ranks']) != 6:
            raise ValueError('Naturally closed passing six-card component required')
    refs = {(x['rank'], x['case']): x for x in packet['preserved_eight_profile_references_metadata_only']}
    rows, evidence, timed = [], [], []
    raw_comparisons = cross_saved_label_hashes = profile_comparisons = 0
    for rank in range(6):
        old_row = checked(old['ranks'][rank]); new_row = checked(new['ranks'][rank])
        if any(x['physical_index'] != rank or x['strict_component_pass'] is not True
            or x['allocator_backend'] != 'cudaMallocAsync' or x['optimizer_steps'] != 0 for x in (old_row, new_row)):
            raise ValueError('Exact physical-card/raw/noStep/allocator metadata required')
        if old_row['GPU_uuid'] != new_row['GPU_uuid']: raise ValueError('Same physical GPU UUID required')
        for case in ('global', 'local'):
            current = new_row['cases'][case]
            for phase in ('thirtytwo', 'eight_after'):
                for check in current['checks'][phase].values():
                    if check['raw_bytes_exact'] is not True or check['exact_equal'] is not True:
                        raise ValueError('Full raw B/C/B bytes required')
                    raw_comparisons += 1
            for phase in ('eight_before', 'thirtytwo', 'eight_after'):
                hashes = current['runs'][phase]['tensor_sha256']
                reference = old_row['cases'][case]['runs']['eight']['tensor_sha256']
                if set(hashes) != {'forward', 'dQ', 'dK', 'dV'} or hashes != reference:
                    raise ValueError('All four saved-eight per-label hashes required')
                cross_saved_label_hashes += len(hashes)
            times = {phase: current['runs'][phase]['timing'] for phase in ('eight_before', 'thirtytwo', 'eight_after')}
            bw_base = (times['eight_before']['backward_wall_seconds']+times['eight_after']['backward_wall_seconds'])/2
            fw_base = (times['eight_before']['forward_wall_seconds']+times['eight_after']['forward_wall_seconds'])/2
            timed.append({'physical_index': rank, 'GPU_name': new_row['GPU_name'], 'case': case,
                'forward_wall_seconds': {p: t['forward_wall_seconds'] for p,t in times.items()},
                'backward_wall_seconds': {p: t['backward_wall_seconds'] for p,t in times.items()},
                'FW_plus_BW_wall_seconds': {p: t['forward_wall_seconds']+t['backward_wall_seconds'] for p,t in times.items()},
                'BW_reduction_vs_mean_B_controls_percent': 100*(1-times['thirtytwo']['backward_wall_seconds']/bw_base),
                'FW_plus_BW_reduction_vs_mean_B_controls_percent': 100*(1-(times['thirtytwo']['forward_wall_seconds']+times['thirtytwo']['backward_wall_seconds'])/(fw_base+bw_base)),
                'B_after_over_B_before_BW_drift_percent': 100*(times['eight_after']['backward_wall_seconds']/times['eight_before']['backward_wall_seconds']-1),
                'peak_reserved_bytes': {p: t['peak_reserved_bytes'] for p,t in times.items()},
                'peak_allocated_bytes': {p: t['peak_allocated_bytes'] for p,t in times.items()},
                'timer_scope': times['thirtytwo']['timing_scope'], 'single_triplet_not_repeated_confidence_interval': True})
            old_spec = refs[(rank, case)]['operator_summary']
            if (refs[(rank, case)]['source_rank'] != old['ranks'][rank]
                or old_spec != old_row['cases'][case]['profiles']['8']['operator_summary']):
                raise ValueError('Worker packet/old closed profile links differ')
            new_profile = new_row['cases'][case]['profiles']['32']; new_spec = new_profile['operator_summary']
            if new_profile['strict_bytes_pass'] is not True or new_profile['timing_excluded_from_BCB'] is not True:
                raise ValueError('Untimed strict C32 profile required')
            for check in new_profile['checks_against_eight_after'].values():
                if check['raw_bytes_exact'] is not True or check['exact_equal'] is not True:
                    raise ValueError('Profile full raw bytes required')
                profile_comparisons += 1
            for spec, mode in ((old_spec, 8), (new_spec, 32)):
                expected = (OLD if mode == 8 else NEW)/f'rank-{rank}'/case/f'operators-{mode}.json'
                if Path(spec['path']) != expected: raise ValueError('Exact operator-summary path required')
            a, b = census(checked(old_spec, 8*2**20)), census(checked(new_spec, 8*2**20))
            rows.append({'physical_index': rank, 'GPU_name': new_row['GPU_name'], 'case': case,
                'eight': a, 'thirtytwo': b, 'same_selected_symbols': a['symbols'] == b['symbols'],
                'profile_selected_activity_span_ratio_32_over_8': b['CUDA_activity_first_start_to_last_end_us']/a['CUDA_activity_first_start_to_last_end_us'],
                'ratio_is_untimed_profile_observation_not_speed_acceptance': True})
            evidence.extend([old_spec, new_spec])
    return {'kind': 'ROOT_V8_8_vs_32_overlap_CPU_readout_v1', 'status': 'pass_metadata_analysis_only',
        'inputs': {'worker_packet': {'path': str(PACKET), 'sha256': PACKET_SHA},
            'old_closed': {'path': str(OLD/'root_actual_component_closed_v1.json'), 'sha256': OLD_CLOSED_SHA},
            'new_closed': {'path': str(NEW/'root_actual_component_closed_v1.json'), 'sha256': closed_sha},
            'operator_summaries': evidence}, 'exact_symbol_predicate': list(PREDICATE), 'rows': rows,
        'separate_timed_single_BCB_triplets': timed,
        'exact_counts': {'new_BCB_raw_tensor_comparisons': raw_comparisons,
            'new_BCB_true_raw_bytes_exact_plus_exact_equal_flags': 2*raw_comparisons,
            'cross_saved_eight_per_label_hash_comparisons': cross_saved_label_hashes,
            'untimed_C32_raw_tensor_comparisons': profile_comparisons},
        'runtime_actions': 0, 'trace_or_tensor_payload_reads': 0, 'full_model_promotion': False,
        'limits': ['Only original FP32 attention backward kernels selected; forward/copies/CPU drains excluded.',
            'Profile observations are untimed; no substitution for separate B/C/B elapsed results or clocks.',
            'Activity overlap and grid requests do not reveal resident CTAs, active SMs, occupancy, useful FLOPs or MFU.',
            'Profiler estimated occupancy fields are not used; no full-cycle physical floor or production/32k claim.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--execute', action='store_true')
    parser.add_argument('--closed-sha'); parser.add_argument('--self-check', action='store_true'); args = parser.parse_args()
    if args.self_check:
        items = [{'symbol': PREDICATE[0]+PREDICATE[1], 'timestamp_us': i//2, 'duration_us': 2.,
            'launch_metadata': {'grid': [1,4,1], 'block': [128,1,1], 'stream': i%2}} for i in range(72)]
        row = census({'kernels': items})
        assert row['max_reported_kernel_activity_overlap'] == 4 and row['SUM_kernel_duration_us'] == 144.
        assert row['union_of_selected_CUDA_kernel_activity_us'] == 37. and row['maximum_sum_of_in_flight_requested_grid_CTAs'] == 16
        print('PASS CPU interval sweep/tied endpoints/overlap request arithmetic'); return
    if not args.execute:
        print(json.dumps({'CPU_dry_only': True, 'new_closed_SHA_required': True, 'runtime_actions': 0})); return
    if args.closed_sha is None: raise ValueError('Exact natural32closure SHA required')
    result = run(args.closed_sha); output = Path(__file__).with_suffix('.json')
    with output.open('x') as handle: json.dump(result, handle, indent=2, sort_keys=True); handle.write('\n')
    print(json.dumps({'path': str(output), 'sha256': hashlib.sha256(output.read_bytes()).hexdigest()}))


if __name__ == '__main__': main()
