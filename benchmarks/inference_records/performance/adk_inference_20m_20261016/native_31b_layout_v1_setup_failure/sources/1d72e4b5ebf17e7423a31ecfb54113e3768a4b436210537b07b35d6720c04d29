"""Bounded, queue-owned hardware-metric admission on physical GPUs0–5 only."""
import argparse
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import time

from inference_bench import sha, write
from gpu_queue import UUIDS


NSYS = Path('/home/kd/.local/opt/nvidia/nsight-systems/2026.3.2/bin/nsys')
GROUPS = {'gb20x': [0, 1, 5], 'ad10x': [2, 3, 4]}


def run(output, campaign_collector=False):
    if os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') != [UUIDS[i] for i in range(6)]:
        raise ValueError('Reserve exactly the pinned GPUs0–5 through the queue')
    output.mkdir(parents=True, exist_ok=False)
    write(output / 'provenance.json', dict(profiler=str(NSYS), source_sha256=sha(Path(__file__)),
        gpu_groups=GROUPS, gpu_uuids={i: UUIDS[i] for i in range(6)},
        campaign_collector=campaign_collector,
        scope='Bounded idle metric-access/lifecycle probe, no model throughput or MFU claim. GPU6 excluded.'))
    if campaign_collector:
        from inference_adk_metrics import HardwareCollectors
        collector = HardwareCollectors(output)
        try:
            collector.start()
            time.sleep(2)
        finally:
            collector.close()
        codes = json.loads((output / 'collector_exit.json').read_text())
    else:
        processes, logs = {}, {}
        try:
            for metric_set, devices in GROUPS.items():
                command = [str(NSYS), 'profile', '--sample=none', '--cpuctxsw=none', '--trace=none',
                    '--gpu-metrics-devices=' + ','.join(map(str, devices)), '--gpu-metrics-set=' + metric_set,
                    '--gpu-metrics-frequency=100', '--export=sqlite', '--output=' + str(output / metric_set),
                    '/usr/bin/sleep', '5']
                write(output / f'{metric_set}.command.json', command)
                logs[metric_set] = (output / f'{metric_set}.log').open('w')
                processes[metric_set] = subprocess.Popen(command, stdout=logs[metric_set], stderr=subprocess.STDOUT)
            codes = {name: process.wait(timeout=70) for name, process in processes.items()}
        finally:
            for process in processes.values():
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            for log in logs.values():
                log.close()
    rows = {}
    for name in GROUPS:
        database = output / f'{name}.sqlite'
        if not database.exists():
            rows[name] = dict(sqlite_present=False, exit_code=codes[name])
            continue
        with sqlite3.connect(f'file:{database}?mode=ro', uri=True) as connection:
            tables = [r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            count = connection.execute('SELECT count(*) FROM GPU_METRICS').fetchone()[0] if 'GPU_METRICS' in tables else 0
            rows[name] = dict(sqlite_present=True, exit_code=codes[name], metric_rows=count, tables=tables)
    allowed_codes = (0, 130) if campaign_collector else (0,)
    passed = all(row['exit_code'] in allowed_codes and row.get('metric_rows', 0) > 0 for row in rows.values())
    write(output / 'completion.json', dict(completed=True, metric_access_passed=passed, groups=rows,
        controlled_interrupt=campaign_collector, accepted_exit_codes=allowed_codes,
        scope='Idle hardware-counter access only. Controlled SIGINT may return130 after report export. '
              'Nonempty rows require subsequent device/metric/coverage audit.'))
    if not passed:
        raise RuntimeError('Hardware metric access failed; preserve profiler logs before a full campaign')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--campaign-collector', action='store_true')
    args = parser.parse_args()
    run(args.output, args.campaign_collector)
