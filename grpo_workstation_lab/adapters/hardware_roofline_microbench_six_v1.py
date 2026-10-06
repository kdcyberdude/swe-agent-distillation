"""Fixed-six synthetic calibration; ROOT-owned probe required, default CPU-dry.

Only the V1 timing helper changes. CPU/Gloo barriers bracket each trial outside
both timers. ROOT owns lease/cgroup/admission and passive clock observations.
"""
import ast
import copy
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import hardware_roofline_microbench_v1 as original


ORIGINAL_SHA = '39780a4fe885f26800b6749691e8dfc88b40716a6d9e89ef1215b74a62649d2b'
if hashlib.sha256(Path(original.__file__).read_bytes()).hexdigest() != ORIGINAL_SHA:
    raise ValueError('Exact sealed single-GPU synthetic leaf required')


def stamp():
    return {'UTC': datetime.now(timezone.utc).isoformat(), 'time_ns': time.time_ns(),
        'monotonic_ns': time.monotonic_ns()}


def synchronized_timed(torch, name, call, work, unit):
    barrier = torch.distributed.barrier
    barrier()
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    barrier()
    device_seconds, host_seconds, trials = [], [], []
    for trial in range(10):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        barrier()
        started = stamp()
        host_start = time.perf_counter()
        start.record()
        call()
        end.record()
        end.synchronize()
        host_seconds.append(time.perf_counter() - host_start)
        ended = stamp()
        device_seconds.append(start.elapsed_time(end) / 1000)
        trials.append({'trial': trial, 'start': started, 'end': ended})
        barrier()
    median = statistics.median(device_seconds)
    return {'phase': name, 'work_per_call': work, 'work_unit': unit,
        'CUDA_event_seconds': device_seconds, 'host_completion_seconds': host_seconds,
        'CUDA_event_median_seconds': median,
        'host_completion_median_seconds': statistics.median(host_seconds),
        'CUDA_event_median_work_per_second': work / median,
        'CPU_Gloo_barriers_excluded_from_both_timers': True, 'trials': trials}


# Keep every V1 allocation, GEMM/copy, numeric control, release and cap check.
_original_measure = next(node for node in ast.parse(Path(original.__file__).read_text()).body
    if isinstance(node, ast.FunctionDef) and node.name == 'measure')
_measure_tree = copy.deepcopy(_original_measure)
_changes = 0
for _node in ast.walk(_measure_tree):
    if isinstance(_node, ast.FunctionDef) and _node.name == 'timed':
        _node.body = ast.parse('return synchronized_timed(torch, name, call, work, unit)').body
        _changes += 1
if _changes != 1:
    raise ValueError('Exactly one original timing helper replacement required')
_scope = {**vars(original), 'synchronized_timed': synchronized_timed}
exec(compile(ast.fix_missing_locations(ast.Module(body=[_measure_tree], type_ignores=[])),
    __file__, 'exec'), _scope)


def worker(output):
    rank = int(os.environ.get('RANK', '-1'))
    if rank not in range(6) or os.environ.get('WORLD_SIZE') != '6' or os.environ.get('LOCAL_RANK') != str(rank):
        raise ValueError('Only fixed one-host six-rank execution is supported')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(rank)  # Before Torch import in this fresh child.
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise ValueError('Original COMMON setting required before Torch import')
    import torch
    torch.distributed.init_process_group('gloo', timeout=timedelta(seconds=180))
    try:
        result = _scope['measure'](rank)
        result.update({'rank': rank, 'kind': 'hardware_roofline_microbench_six_worker_v1',
            'all_six_trials_coordinated_by_CPU_Gloo': True,
            'not_measured': [x for x in result['not_measured'] if x != 'all-six link contention']})
        with (output / f'rank{rank}.json').open('x') as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
            handle.write('\n')
        torch.distributed.barrier()
    finally:
        torch.distributed.destroy_process_group()


def aggregate(rows):
    if len(rows) != 6 or sorted(row['physical_index'] for row in rows) != list(range(6)):
        raise ValueError('Six distinct selected physical GPU results required')
    if len({len(row['results']) for row in rows}) != 1:
        raise ValueError('All ranks must complete the same phases')
    result = []
    for phase_index in range(len(rows[0]['results'])):
        phase = [row['results'][phase_index] for row in rows]
        if len({(x['phase'], x.get('M'), x.get('K'), x.get('N'), x['work_per_call']) for x in phase}) != 1:
            raise ValueError('Fixed phase shapes/work must match all six ranks')
        rates = []
        for trial in range(10):
            spans = [x['trials'][trial] for x in phase]
            seconds = (max(x['end']['monotonic_ns'] for x in spans)
                - min(x['start']['monotonic_ns'] for x in spans)) / 1e9
            rates.append(sum(x['work_per_call'] for x in phase) / seconds)
        result.append({'phase': phase[0]['phase'], 'M': phase[0].get('M'), 'K': phase[0].get('K'),
            'N': phase[0].get('N'), 'work_unit': phase[0]['work_unit'],
            'all_six_work_per_covering_host_interval_per_second': rates,
            'median_all_six_work_per_second': statistics.median(rates),
            'scope': 'Synthetic payload/logical work over common-host covering trial intervals; '
                'barriers excluded, launch skew included; no counter-measured bus/DRAM traffic'})
    return result


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if not args.execute:
        result = {**original.plan(), 'kind': 'hardware_roofline_microbench_six_v1',
            'fixed_world_size': 6, 'CPU_barrier_backend': 'Gloo', 'master_port': 29830,
            'aggregate_maximum_pinned_host_bytes': 6 * original.COPY_BYTES,
            'per_trial_timestamps': ['UTC', 'time_ns', 'monotonic_ns'],
            'not_measured': [x for x in original.plan()['not_measured'] if x != 'all-six link contention'],
            'lease_or_admission_provided_by_this_leaf': False}
        print(json.dumps(result, indent=2, sort_keys=True))
        return result
    if args.output is None:
        raise ValueError('Create-once ROOT-owned output directory required')
    if args.worker:
        return worker(args.output)
    args.output.mkdir(exist_ok=False)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '0,1,2,3,4,5',
        'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'}
    subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--nnodes=1',
        '--nproc-per-node=6', '--master-addr=127.0.0.1', '--master-port=29830',
        str(Path(__file__).resolve()), '--execute', '--worker', '--output', str(args.output.resolve())],
        env=env, check=True)
    rows = [json.loads((args.output / f'rank{rank}.json').read_text()) for rank in range(6)]
    result = {'kind': 'hardware_roofline_microbench_six_complete_v1',
        'results': aggregate(rows), 'rank_result_paths': [str(args.output / f'rank{x}.json') for x in range(6)],
        'clock_observer_required_for_phase_clock_statistics': True,
        'absolute_hardware_roof_or_training_qualification': False}
    with (args.output / 'result.json').open('x') as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write('\n')
    return result


if __name__ == '__main__':
    main()
