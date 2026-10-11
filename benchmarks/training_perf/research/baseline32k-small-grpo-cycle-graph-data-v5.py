"""Closed fresh TRAIN40 cycle board/counter graphs; no inferred training MFU."""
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
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from sft_pm_prefix_readout_v5 import clock_alignment


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def stamp(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def build(worker):
    began = time.monotonic()
    worker = worker.resolve()
    parent = json.loads((worker/'full-cycle-parent.json').read_text())
    closure = json.loads((worker/'counter-closure.json').read_text())
    require(parent['status'] == 'full_cycle_pass' and not parent['cleanup_errors']
            and not closure['errors'], 'Closed operational result and finalized counters required')
    require(parent['cycle']['fresh_attempts'] == 6 and parent['cycle']['optimizer_steps'] == 0,
            'This readout represents the actual fresh six-attempt zero-update cycle only')
    telemetry = list(csv.DictReader((worker/'telemetry.csv').open()))
    offsets = [datetime.fromisoformat(row['utc']).timestamp()-float(row['monotonic_seconds']) for row in telemetry]
    low_utc, high_utc = min(offsets), max(offsets)
    uuid_gpu = {row['uuid']: gpu for gpu, row in zip((0, 2), telemetry[:2])}
    require(len(uuid_gpu) == 2, 'Two distinct selected board telemetry streams required')
    power = {str(gpu): [] for gpu in (0, 2)}
    for row in telemetry:
        gpu = str(uuid_gpu[row['uuid']])
        power[gpu].append(dict(at_utc=row['utc'], board_watts=float(row['board_power_watts']) if row['board_power_watts'] else None,
            cumulative_energy_mJ=int(row['energy_millijoules']) if row['energy_millijoules'] else None,
            gpu_busy_pct=float(row['gpu_busy_pct']) if row['gpu_busy_pct'] else None))
    bandwidth, captures = {str(gpu): [] for gpu in (0, 2)}, []
    for record in closure['records']:
        require(record['exit_code'] == 0, 'Counter process must finalize successfully')
        path = Path(record['output'])/'capture.jsonl'
        anchors, samples, summaries = [], [], []
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row['type'] == 'clock_anchor': anchors.append(row)
                elif row['type'] == 'sample': samples.append(row)
                elif row['type'] == 'summary': summaries.append(row)
                elif row['type'] == 'error': raise ValueError('Closed counter contains an error')
        alignment = clock_alignment(anchors)
        require(len(summaries) == 1, 'Unique final counter summary required')
        summary = summaries[0]
        lower, upper = [alignment[key] for key in ('offset_min_cpu_minus_monotonic_ns', 'offset_max_cpu_minus_monotonic_ns')]
        gpu = record['gpu']; target = bandwidth[str(gpu)]; peak = 1792 if gpu == 0 else 1008
        previous, covered, totals = 0, 0, [0.]*5
        if target: target.append(dict(at_utc=target[-1]['at_utc'], DRAM_gb_s=None, PCIe_read_gb_s=None, PCIe_write_gb_s=None, gap='counter_epoch_handoff'))
        for index, row in enumerate(samples):
            require(row['index'] == index and row['discard_first'] is (index == 0), 'Original sample indices/guard required')
            if index == 0: continue
            start, end = row['start_cpu_ns'], row['end_cpu_ns']; values = row['metric_values_bytes']
            require(0 < start < end and start >= previous and len(values) == 5
                    and all(math.isfinite(v) and v >= 0 for v in values), 'Final nonoverlapping five-byte metrics required')
            seconds = (end-start)/1e9; covered += end-start; totals = [a+b for a,b in zip(totals,values)]
            utc_low = (end-upper)/1e9+low_utc; utc_high = (end-lower)/1e9+high_utc
            if previous and start > previous: target.append(dict(at_utc=stamp((start-upper)/1e9+low_utc), DRAM_gb_s=None, PCIe_read_gb_s=None, PCIe_write_gb_s=None, gap='uncovered_counter_interval'))
            rates = [v/seconds/1e9 for v in values]
            target.append(dict(at_utc=stamp((utc_low+utc_high)/2), utc_end_bounds=[stamp(utc_low),stamp(utc_high)],
                seconds=seconds, DRAM_gb_s=rates[2], PCIe_read_gb_s=rates[3], PCIe_write_gb_s=rates[4],
                DRAM_reference_pct=100*rates[2]/peak, PCIe_read_reference_pct=100*rates[3]/31.5076923077,
                PCIe_write_reference_pct=100*rates[4]/31.5076923077, phase=record['phase'], evidence=str(path)))
            previous = end
        require(covered == summary['covered_ns'] and len(samples)-1 == summary['accepted_samples']
                and math.isclose(totals[2], summary['total_bytes'], rel_tol=1e-8), 'Retained sample totals disagree with original final summary')
        captures.append(dict(gpu=gpu, phase=record['phase'], path=str(path), sha256=sha(path),
            covered_seconds=covered/1e9, actual_counter_bytes=totals, nominal_DRAM_gb_s=peak,
            covered_interval_mean_gb_s=[v/covered for v in totals], clock_alignment=alignment))
    duration = parent['complete_parent_wall_seconds']
    averages = {}
    for gpu in (0, 2):
        selected = [row for row in captures if row['gpu'] == gpu]
        totals = [sum(row['actual_counter_bytes'][i] for row in selected) for i in range(5)]
        covered = sum(row['covered_seconds'] for row in selected)
        averages[str(gpu)] = dict(covered_seconds=covered, measured_coverage_pct=100*covered/duration,
            current_job_mean_gb_s_lower_bound=[v/duration/1e9 for v in totals], missing_edge_gap_bytes=None)
    return dict(schema='baseline32k_small_GRPO_fresh_cycle_measurement_graphs_v5', refreshed_utc=datetime.now(timezone.utc).isoformat(),
        job=worker.parent.name, current_job_parent_seconds=duration, context_cap=32768,
        time_axis='Actual UTC; render in Asia/Kolkata. Counter UTC estimates use actual telemetry clock anchors with explicit bounds.',
        current_job_start_utc=telemetry[0]['utc'], current_job_end_utc=telemetry[-1]['utc'],
        measurement_scope='Fresh task40 cycle only: all six original seeds, tools and graders, prior skip-state restore, audit, zero-variance skip, actor reload and fresh learner restore. Continuous875.55-second parent; no genuine backward/Adam update or qualified training baseline.',
        logical_recipe_GPU_indices=[0,2], exclusive_reservation_GPU_indices=list(range(6)), unsampled_GPU_indices=[1,3,4,5],
        unsampled_board_power_energy=None, full_six_board_power_energy=None,
        board_power_points=power, bandwidth_points=bandwidth, counter_captures=captures, per_board_averages=averages,
        board_energy=parent['board_energy']['measured_runtime_cycle_energy'], board_energy_scope=parent['board_energy']['scope'],
        useful_MFU_points=[], useful_MFU_pct=None, genuine_updates=0, optimizer_steps=parent['cycle']['optimizer_steps'],
        qualified_complete_cycle=False, numerical_qualified=False, pilot_quality_qualified=False, broader_quality_qualified=False,
        qualification_status='No qualified complete-cycle result yet: earned all-zero group, genuine backward/Adam update skipped.',
        nominal_references=dict(DRAM_gb_s={'0':1792,'2':1008}, PCIe_each_direction_gb_s=31.5076923077,
            scope='Nominal memory bandwidth and Gen4x16 endpoint encoding capacity; not measured cable or achievable workload ceilings.'),
        scheduling_prefix_gap_seconds=0, counter_overhead_measured=False,
        evidence={str(worker/name):sha(worker/name) for name in ('full-cycle-parent.json','counter-closure.json','telemetry.csv','update/prior-skip-carry.json','update/learner-result.json','restore/learner-result.json')},
        source_sha256=sha(__file__), CPU_seconds=time.monotonic()-began, CPU_affinity=[46], GPU_Docker_framework_calls=0)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--closed-worker',type=Path); parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.closed_worker:
        require(os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')=='', 'Allocated CPU46/empty CUDA required')
        resource.setrlimit(resource.RLIMIT_AS,(256*2**20,256*2**20)); signal.alarm(60)
        result=build(args.closed_worker)
        with args.output.open('x') as stream: json.dump(result,stream,allow_nan=False,separators=(',',':'));stream.write('\n')
        print(json.dumps(dict(output=str(args.output),sha256=sha(args.output),bytes=args.output.stat().st_size,CPU_seconds=result['CPU_seconds'])))
    else: print('{"default_off":true,"GPU_Docker_framework_calls":0}')
