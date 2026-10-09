"""Run the frozen CPU47 readout only after the actual hot7 pair closes."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-native-packed-backward-resume-20261008-fullhot7-'


def read(path):
    return json.loads(Path(path).read_text())


def main():
    recipe = read(HERE / (PREFIX + 'readout-root-recipe-v1.json'))
    plan = Path(recipe['CPU_admitted_path'])
    receipt_path = HERE / (PREFIX + 'readout-monitor-receipt-v1.json')
    log_path = HERE / (PREFIX + 'readout-monitor-log-v1.txt')
    assert not receipt_path.exists() and not log_path.exists()
    assert sorted(os.sched_getaffinity(0)) == [43]
    for arm in recipe['operation'].values():
        receipt = read(Path(arm['job']) / 'receipt.json')
        assert receipt['exit_code'] == 0 and not receipt['timed_out']
        assert receipt['reason'] == 'completed' and not receipt.get('resource_violation')
    began = time.monotonic()
    peak, violation = 0, None
    with log_path.open('x') as log:
        process = subprocess.Popen(recipe['command'], stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        while process.poll() is None:
            pending, seen, rss = [process.pid], set(), 0
            while pending:
                pid = pending.pop()
                if pid in seen:
                    continue
                seen.add(pid)
                try:
                    base = Path(f'/proc/{pid}')
                    rows = (base / 'status').read_text().splitlines()
                    rss += int(next(r.split()[1] for r in rows if r.startswith('VmRSS:'))) * 1024
                    pending.extend(map(int, (base / 'task' / str(pid) / 'children').read_text().split()))
                except (FileNotFoundError, ProcessLookupError, StopIteration):
                    pass
            peak = max(peak, rss)
            if peak > 200 * 2**20 or time.monotonic() - began > 120:
                violation = 'RSS cap' if peak > 200 * 2**20 else 'outer time cap'
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=2)
                break
            time.sleep(.05)
    report = dict(command=recipe['command'], child_pid=process.pid,
                  exit_code=process.wait(), resource_violation=violation,
                  monitored_peak_RSS_sum_bytes=peak, outer_seconds=time.monotonic() - began,
                  parent_CPU=43, worker_CPU=47, math_threads=1, CUDA_VISIBLE_DEVICES='',
                  AS_cap_bytes=2**31, inner_seconds=110, outer_cap_seconds=120,
                  monitor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  admitted_plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest())
    with receipt_path.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps(report))
    assert report['exit_code'] == 0 and violation is None


if __name__ == '__main__':
    main()
