"""Offline finalized TRAIN8 collection graphs; no inferred whole-cycle MFU."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import time

from sft_pm_prefix_readout_v5 import clock_alignment

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-TRAIN8-collection-v5'
REFERENCES = HERE.parent/'references.json'
METRICS = ('DRAM_read_gb_s', 'DRAM_write_gb_s', 'DRAM_gb_s', 'PCIe_read_gb_s', 'PCIe_write_gb_s')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def stamp(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def identity(path):
    row = path.stat()
    return row.st_dev, row.st_ino, row.st_size, row.st_mtime_ns, row.st_ctime_ns


def bucket_add(buckets, start, end, values, duration):
    # Each whole observed interval belongs to its midpoint's UTC second.
    # No bytes are interpolated into another interval or across a gap.
    second = math.floor((start+end)/2)
    item = buckets.setdefault(second, [0., [0.]*len(values), start, end, 0])
    item[0] += duration
    item[1] = [old+value for old, value in zip(item[1], values)]
    item[2], item[3], item[4] = min(item[2], start), max(item[3], end), item[4]+1


def points(buckets, names):
    result = []
    for second, (seconds, values, start, end, count) in sorted(buckets.items()):
        result.append(dict(at_utc=stamp(second+.5), observed_start_utc=stamp(start),
            observed_end_utc=stamp(end), covered_seconds=seconds, sample_intervals=count,
            **dict(zip(names, [value/seconds for value in values]))))
    return result


def board_readout(path, uuids):
    before = identity(path)
    streams = {uuid: dict(points={}, first=None, last=None, gaps=[], counter_missing=0,
        energy_first=None, energy_last=None, previous=None) for uuid in uuids}
    offsets = []
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            require(row['uuid'] in streams, 'Unexpected GPU in six-board telemetry')
            target = streams[row['uuid']]
            utc, mono = datetime.fromisoformat(row['utc']).timestamp(), float(row['monotonic_seconds'])
            require(math.isfinite(mono), 'Finite telemetry monotonic timestamp required')
            offsets.append(utc-mono)
            power = float(row['board_power_watts']) if row['board_power_watts'] else None
            energy = int(row['energy_millijoules']) if row['energy_millijoules'] else None
            require(power is None or math.isfinite(power) and power >= 0, 'Invalid board power')
            current = dict(utc=utc, mono=mono, power=power, energy=energy)
            previous = target['previous']
            if previous:
                duration = mono-previous['mono']
                require(duration > 0 and utc > previous['utc'], 'Board timestamps reordered')
                if duration <= 1 and previous['power'] is not None and power is not None:
                    bucket_add(target['points'], previous['utc'], utc,
                        [duration*(previous['power']+power)/2], duration)
                else:
                    target['gaps'].append(dict(start_utc=stamp(previous['utc']), end_utc=stamp(utc),
                        reason='missing_power_or_sampling_gap_over_one_second'))
            if energy is None:
                target['counter_missing'] += 1
            else:
                require(energy >= 0 and (target['energy_last'] is None
                    or energy >= target['energy_last']['energy']), 'Observed board energy reset')
                if target['energy_first'] is None: target['energy_first'] = current
                target['energy_last'] = current
            if target['first'] is None: target['first'] = current
            target['last'], target['previous'] = current, current
    require(identity(path) == before and all(row['first'] is not None for row in streams.values()),
        'Finalized six-board telemetry required')
    power, energy = {}, {}
    for gpu, uuid in enumerate(uuids):
        row = streams[uuid]
        power[str(gpu)] = dict(points=points(row['points'], ('board_watts',)), gaps=row['gaps'],
            first_utc=stamp(row['first']['utc']), last_utc=stamp(row['last']['utc']), evidence=str(path))
        first, last = row['energy_first'], row['energy_last']
        elapsed = last['mono']-first['mono'] if first and last else 0
        joules = (last['energy']-first['energy'])/1000 if elapsed > 0 else None
        energy[str(gpu)] = dict(uuid=uuid, joules=joules, covered_seconds=elapsed or None,
            mean_board_watts=joules/elapsed if joules is not None else None,
            first_counter_utc=stamp(first['utc']) if first else None,
            last_counter_utc=stamp(last['utc']) if last else None,
            missing_counter_reads=row['counter_missing'],
            telemetry_boundary_counters_present=first == row['first'] and last == row['last'])
    return power, energy, (min(offsets), max(offsets))


def capture_readout(record, utc_offsets, peak, uuid):
    require(record.get('exit_code') == 0, 'Every plotted counter must finalize successfully')
    path = Path(record['output'])/'capture.jsonl'
    before = identity(path)
    anchors, summary, config, target, final_begin, final_end = [], None, None, None, None, None
    counts, stages, metrics, digest = {}, [], [], hashlib.sha256()
    last_decode, disabled = None, False
    with path.open('rb') as stream:
        for line in stream:
            digest.update(line); row = json.loads(line); kind = row['type']
            counts[kind] = counts.get(kind, 0)+1
            require(kind not in ('error', 'final_timestamp_instability'), 'Closed counter failed')
            if kind == 'clock_anchor': anchors.append(row)
            elif kind == 'config': config = row
            elif kind == 'target': target = row
            elif kind == 'metric': metrics.append(row)
            elif kind == 'decode':
                require(row['return_code'] == 0 and not row['overflow'] and row['stop_reason'] in (0, 2), 'Counter decode failed')
                last_decode = row
            elif kind == 'finalization_begin': final_begin = row
            elif kind == 'finalization_end': final_end = row
            elif kind == 'final_timestamp_stability': stages.append(row)
            elif kind == 'sampling_disabled': disabled = row['success']
            elif kind == 'summary': summary = row
    require(counts.get('config') == counts.get('target') == counts.get('summary') == 1
        and config['num_passes'] == 1 and config['availability_verified_on_device']
        and target['physical_index'] == record['gpu'] and target['uuid'] == uuid
        and target['cuda_ordinal'] == 0 and target['period_ns'] == 100000000,
        'Actual single-pass100ms device target required')
    chip = 'gb202' if record['gpu'] in (0,1,5) else 'ad102'
    prefix = 'dram__bytes_op_' if chip == 'gb202' else 'dram__bytes_'
    require(config['chip'] == chip and [row['name'] for row in metrics] ==
        [prefix+'read.sum', prefix+'write.sum', 'dram__bytes.sum', 'pcie__read_bytes.sum', 'pcie__write_bytes.sum']
        and all(row['unit'] == 'byte' and row['scope'] == 'device' for row in metrics), 'Architecture-specific byte metrics required')
    count = counts.get('sample', 0)
    require(count > 1 and all(counts.get(kind) == count for kind in
        ('sample_observation', 'final_timestamp_snapshot', 'final_sample_before_validation'))
        and final_begin['sampling_stopped'] and final_begin['complete_drain']
        and final_begin['further_decode_calls'] == 0 and final_begin['completed_samples'] == count
        and all(final_end[key] for key in ('counter_image_unchanged', 'all_metric_values_match_online', 'strict_final_intervals_valid'))
        and [row['stage'] for row in stages] == ['before_metrics', 'after_metrics']
        and all(row['all_bit_exact'] and row['samples_requeried'] == count for row in stages)
        and disabled and last_decode['stop_reason'] == 2, 'Final immutable-image ledger required')
    alignment = clock_alignment(anchors)
    alignment.pop('anchor_offset_bounds_ns')  # Raw anchor evidence remains linked.
    low, high = alignment['offset_min_cpu_minus_monotonic_ns'], alignment['offset_max_cpu_minus_monotonic_ns']
    clock_low, clock_high = utc_offsets
    buckets, gaps, total, previous, covered, gap_ns, index, final = {}, [], [0.]*5, 0, 0, 0, 0, None
    first_start, last_end = None, None
    with path.open('rb') as stream:
        for line in stream:
            if not line.startswith((b'{"type":"sample",', b'{"type":"final_sample_before_validation",')): continue
            row = json.loads(line)
            if row['type'] == 'final_sample_before_validation': final = row; continue
            require(row['index'] == index and row['discard_first'] is (index == 0)
                and final['index'] == index and final['metric_values_match_online']
                and (row['start_cpu_ns'], row['end_cpu_ns'], row['metric_values_bytes'])
                    == (final['start_cpu_ns'], final['end_cpu_ns'], final['metric_values_bytes']), 'Final sample ledger changed')
            index += 1
            if row['discard_first']: continue
            start, end, values = row['start_cpu_ns'], row['end_cpu_ns'], row['metric_values_bytes']
            require(0 < start < end and start >= previous and len(values) == 5
                and all(math.isfinite(value) and value >= 0 for value in values)
                and math.isclose(values[0]+values[1], values[2], rel_tol=16*2**-52, abs_tol=1), 'Invalid five-counter interval')
            start_low, start_high = (start-high)/1e9+clock_low, (start-low)/1e9+clock_high
            end_low, end_high = (end-high)/1e9+clock_low, (end-low)/1e9+clock_high
            if previous and start > previous:
                gap_ns += start-previous
                gaps.append(dict(start_utc=stamp((previous-high)/1e9+clock_low), end_utc=stamp(start_high), reason='uncovered_counter_interval'))
            bucket_add(buckets, (start_low+start_high)/2, (end_low+end_high)/2,
                [value/1e9 for value in values], (end-start)/1e9)
            covered += end-start; total = [old+value for old, value in zip(total, values)]
            if first_start is None: first_start = [start_low, start_high]
            last_end, previous = [end_low, end_high], end
    require(identity(path) == before and index == count and summary['accepted_samples'] == count-1
        and summary['covered_ns'] == covered and summary['gap_ns'] == gap_ns
        and summary['discarded_guard_samples'] == 1 and summary['incomplete_trailing_samples'] == 0
        and math.isclose(total[2], summary['total_bytes'], rel_tol=1e-8), 'Final sample totals disagree with original summary')
    output = points(buckets, METRICS)
    for row in output:
        row.update(DRAM_reference_pct=100*row['DRAM_gb_s']/peak,
            PCIe_read_reference_pct=100*row['PCIe_read_gb_s']/31.5076923077,
            PCIe_write_reference_pct=100*row['PCIe_write_gb_s']/31.5076923077)
    return dict(gpu=record['gpu'], phase=record['phase'], counter_epoch=record['counter_epoch'],
        points=output, gaps=gaps, first_start_utc_bounds=[stamp(value) for value in first_start],
        last_end_utc_bounds=[stamp(value) for value in last_end], covered_seconds=covered/1e9,
        actual_counter_bytes=total, covered_interval_mean_gb_s=[value/covered for value in total],
        clock_alignment=alignment, evidence=str(path), sha256=digest.hexdigest())


def build(job):
    began, began_cpu = time.monotonic(), time.process_time(); job = job.resolve(); worker = job/'worker'
    require(job == JOB, 'Exact prepared actual TRAIN8 collection job required')
    spec, launch, receipt, parent, closure = [json.loads(path.read_text()) for path in
        (job/'job.json', job/'launch.json', job/'receipt.json', worker/'result.json', worker/'large-counter-closure.json')]
    require(receipt['finished_utc'] and type(receipt['exit_code']) is int
        and spec['gpus'] == launch['gpus'] == receipt['gpus'] == list(range(6))
        and sha(job/'job.json') == launch['job_sha256'] and spec['source_sha256'] == launch['source_sha256']
        and closure['exclusive_reservation'] == list(range(6)) and closure['GPU6_excluded'], 'Actual closed exclusive six-card queue receipt required')
    duration = receipt['wall_seconds']; require(math.isfinite(duration) and duration > 0, 'Actual parent process duration required')
    refs = json.loads(REFERENCES.read_text())
    peaks = {gpu: refs['gpus'][refs['installed']['training_gpu_models'][gpu]]['vram_gb_s'] for gpu in range(6)}
    power, energy, offsets = board_readout(worker/'telemetry.csv', launch['uuids'])
    traces = [capture_readout(record, offsets, peaks[record['gpu']], launch['uuids'][record['gpu']]) for record in closure['records']]
    require({row['gpu'] for row in traces} == set(range(6)), 'Finalized all-six counter captures required')
    averages, bandwidth = {}, {}
    for gpu in range(6):
        selected = sorted((row for row in traces if row['gpu'] == gpu), key=lambda row: row['counter_epoch'])
        edge_gaps = [dict(start_utc=launch['started_utc'], end_utc=selected[0]['first_start_utc_bounds'][1],
            reason='uncovered_parent_startup_edge'), dict(start_utc=selected[-1]['last_end_utc_bounds'][0],
            end_utc=receipt['finished_utc'], reason='uncovered_parent_tail_edge')]
        edge_gaps += [dict(start_utc=left['last_end_utc_bounds'][0], end_utc=right['first_start_utc_bounds'][1],
            reason='counter_epoch_handoff') for left, right in zip(selected, selected[1:])]
        covered = sum(row['covered_seconds'] for row in selected)
        totals = [sum(row['actual_counter_bytes'][index] for row in selected) for index in range(5)]
        averages[str(gpu)] = dict(covered_seconds=covered, measured_coverage_pct=100*covered/duration,
            whole_parent_mean_gb_s_lower_bound=dict(zip(METRICS, [value/duration/1e9 for value in totals])), missing_edge_gap_bytes=None)
        bandwidth[str(gpu)] = dict(epochs=selected, edge_and_epoch_gaps=edge_gaps)
    return dict(schema='baseline32k_large_GRPO_closed_collection_graphs_v5', refreshed_utc=datetime.now(timezone.utc).isoformat(),
        job=job.name, task_number=8, task_id='requests_7505', context_cap=32768,
        time_axis='Actual UTC; display in Asia/Kolkata. One-second bins contain whole observed intervals by midpoint, weighted by their durations. Missing intervals are gaps.',
        parent_start_utc=launch['started_utc'], parent_end_utc=receipt['finished_utc'], parent_process_seconds=duration,
        collection_callback_seconds=parent['wall_seconds'], collection_phase_completed=parent['collection_phase_completed'],
        parent_error=parent['error'], cleanup_errors=parent['cleanup_errors'], actual_exclusive_reservation=list(range(6)),
        original_actor=[5], original_summary=[2,3,4], reserved_idle_roles=[0,1],
        board_power_points=power, board_energy_per_gpu=energy,
        six_board_energy_joules=sum(row['joules'] for row in energy.values()) if all(row['joules'] is not None for row in energy.values()) else None,
        board_energy_scope='Sum of actual per-board NVML cumulative-counter deltas over each reported first/last counter interval. Per-card intervals differ slightly; includes idle/graphics, startup/episodes/cleanup. Excludes unobserved parent edges, CPU/RAM/PSU losses.',
        bandwidth_points=bandwidth, per_board_averages=averages,
        bandwidth_scope='Actual device-wide finalized DRAM/PCIe endpoint bytes on all six reserved cards. Startup, owner-transition, interval edges and epoch gaps remain unknown. Whole-parent averages are byte lower bounds, not exact bandwidth utilization.',
        nominal_references=dict(DRAM_gb_s=peaks, PCIe_each_direction_gb_s=31.5076923077,
            evidence=str(REFERENCES), sha256=sha(REFERENCES), scope='Nominal memory bandwidth and Gen4x16 endpoint encoding capacity, not measured cable or workload ceilings.'),
        useful_MFU_points=[], useful_MFU_pct=None, optimizer_steps=0, complete_cycles=0,
        qualified_complete_cycle=False, qualification_status='No qualified complete-cycle result yet: complete real K6, useful-work join and genuine learner update/export/reload are pending.',
        numerical_qualified=False, pilot_quality_qualified=False, broader_quality_qualified=False, hardware_limit_proven=False,
        counter_overhead_measured=False, large_episode_group_payloads_read=0, GPU_Docker_framework_calls=0,
        evidence={str(path):sha(path) for path in (job/'job.json', job/'launch.json', job/'receipt.json', worker/'result.json', worker/'large-counter-closure.json', worker/'telemetry.csv')},
        source_sha256=sha(__file__), CPU_seconds=time.process_time()-began_cpu,
        readout_wall_seconds=time.monotonic()-began, CPU_affinity=[45])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--closed-job', type=Path); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.run:
        require(os.sched_getaffinity(0) == {45} and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU45 and empty CUDA required')
        resource.setrlimit(resource.RLIMIT_AS, (512*2**20, 512*2**20))
        resource.setrlimit(resource.RLIMIT_CPU, (60, 60)); signal.alarm(60)
        result = build(args.closed_job)
        with args.output.open('x') as stream: json.dump(result, stream, allow_nan=False, separators=(',', ':')); stream.write('\n')
        print(json.dumps(dict(output=str(args.output), sha256=sha(args.output), bytes=args.output.stat().st_size, CPU_seconds=result['CPU_seconds'])))
    else: print('{"default_off":true,"GPU_Docker_framework_calls":0,"active_payloads_read":0}')
