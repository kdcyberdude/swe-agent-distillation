"""Bound the frozen original TRAIN20 snapshot reset after the six-GPU profile closes."""
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'e2b-next-TRAIN20-'
CAP = 256*2**20


def main():
    assert sorted(os.sched_getaffinity(0)) == [44]
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '1' for k in
               ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS, (CAP, CAP))
    plan_path = HERE / (PREFIX + 'reset-admitted-plan-resume-20261008-v1.json')
    plan = json.loads(plan_path.read_text())
    profile = HERE.parents[2] / 'benchmarks/results/training_perf/gpu_queue/jobs/sft31_native_CPU_layout_critical_profile_resume_20261008_v2/receipt.json'
    gpu = json.loads(profile.read_text())
    assert isinstance(gpu['exit_code'], int)
    assert plan['default_off'] is False and plan['dispatch_allowed'] is True
    for path, digest in plan['source_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    output = Path(plan['expected_reset_result'])
    receipt_path = HERE / (PREFIX + 'snapshot-reset-launch-receipt-resume-20261008-v1.json')
    assert not output.exists() and not receipt_path.exists()
    began, peak, highs, violation = time.monotonic(), 0, {}, None
    with (HERE / (PREFIX + 'snapshot-reset-actual-stdout-resume-20261008-v1.txt')).open('x') as out, \
            (HERE / (PREFIX + 'snapshot-reset-actual-stderr-resume-20261008-v1.txt')).open('x') as err:
        process = subprocess.Popen(plan['command'], stdout=out, stderr=err,
                                   start_new_session=True)
        while process.poll() is None:
            pending, seen, rss = [process.pid, os.getpid()], set(), 0
            while pending:
                pid = pending.pop()
                if pid in seen:
                    continue
                seen.add(pid)
                try:
                    base = Path(f'/proc/{pid}')
                    rows = dict(line.split(':', 1) for line in
                                (base / 'status').read_text().splitlines())
                    rss += int(rows.get('VmRSS', '0 kB').split()[0]) * 1024
                    highs[pid] = max(highs.get(pid, 0),
                                    int(rows.get('VmHWM', '0 kB').split()[0]) * 1024)
                    if pid != os.getpid():
                        pending.extend(map(int, (base / 'task' / str(pid) /
                                                'children').read_text().split()))
                except (FileNotFoundError, ProcessLookupError):
                    pass
            peak = max(peak, rss)
            if peak > CAP or time.monotonic() - began > 120:
                violation = 'process-tree RSS cap' if peak > CAP else 'outer time cap'
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=2)
                break
            time.sleep(.05)
    report = dict(schema='original_TRAIN20_CPU44_snapshot_reset_launch_v1',
                  command=plan['command'], CPU=44, math_threads=1, empty_CUDA=True,
                  launcher_and_reset_RLIMIT_AS_bytes=CAP,
                  process_tree_RSS_cap_bytes=CAP,
                  sampled_process_tree_plus_monitor_peak_RSS_bytes=peak,
                  observed_process_VmHWM_bytes=highs,
                  worker_seconds=110, outer_seconds=120,
                  wall_seconds=time.monotonic() - began,
                  exit_code=process.wait(), resource_failure=violation,
                  reset_source_modified=False, result_created=output.exists(),
                  monitor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  admitted_plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest())
    receipt_path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))
    assert report['exit_code'] == 0 and violation is None and output.exists()


if __name__ == '__main__':
    main()
