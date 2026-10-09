"""Run one root-delegated original CPU readout with a retained bounded receipt."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import time

HERE = Path(__file__).resolve().parent
READER = HERE / 'grpo31_base_epoch_remaining_binder_TRAIN_readout_v3_resume_20261008.py'
READER_SHA = '0c9306a98cc8c0f18b296d51c89ced9ecddbc4fd04effd23e69f79564915fa47'


def pin(path):
    with Path(path).open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {'path': str(Path(path).resolve()), 'sha256': digest}


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","GPU_HTTP_framework_calls":0}')
        return
    if (args.plan is None or args.output is None or sorted(os.sched_getaffinity(0)) != [45]
            or os.environ.get('CUDA_VISIBLE_DEVICES') != '' or os.environ.get('OPENBLAS_NUM_THREADS') != '1'
            or resource.getrlimit(resource.RLIMIT_AS) != (2**31, 2**31)
            or pin(READER)['sha256'] != READER_SHA):
        raise ValueError('Exact delegated CPU45/math1/AS2GiB and frozen original reader required')
    plan = json.loads(args.plan.read_text())
    if (plan['epoch_index'] != 1 or plan['mode'] not in ('chunk', 'join')
            or plan['attempt_index'] not in (4, 5) or plan['default_off'] is not False
            or plan['dispatch_admitted'] is not True or args.output.resolve().parent != HERE
            or args.output.exists()):
        raise ValueError('Only fresh exact admitted epoch1 original pending CURRENT readouts')
    command = ['/usr/bin/python3', str(READER), '--run', '--mode', plan['mode'], '--epoch', '1',
               '--plan', str(args.plan.resolve()), '--output', str(args.output.resolve())]
    stem = args.output.stem
    launch = HERE / (stem + '-CPU-launch-v1.json')
    receipt = HERE / (stem + '-CPU-receipt-v1.json')
    log = HERE / (stem + '-CPU-log-v1.txt')
    started = time.monotonic()
    with log.open('x') as stream:
        child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        ticks = int(Path('/proc', str(child.pid), 'stat').read_text().rsplit(')', 1)[1].split()[19])
        write(launch, {'schema': 'grpo31_epoch1_CPU_actual_launch_v1', 'command': command,
              'pid': child.pid, 'start_ticks': ticks, 'CPU_plan': pin(args.plan), 'reader': pin(READER),
              'launcher': pin(__file__), 'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
              'affinity': [45], 'math_threads': 1, 'CUDA_VISIBLE_DEVICES': '',
              'AS_soft_hard_bytes': list(resource.getrlimit(resource.RLIMIT_AS)),
              'RSS_ceiling_bytes': 650 * 2**20, 'external_seconds': 120, 'worker_seconds': 110})
        reason = 'completed'
        peak = 0
        while child.poll() is None:
            try:
                status = Path('/proc', str(child.pid), 'status').read_text()
                rss = int(next(row.split()[1] for row in status.splitlines() if row.startswith('VmRSS:'))) * 1024
                peak = max(peak, rss)
            except (FileNotFoundError, StopIteration):
                pass
            if peak > 650 * 2**20 or time.monotonic() - started >= 117:
                reason = 'RSS_ceiling_exceeded' if peak > 650 * 2**20 else 'external_timeout'
                child.terminate()
                break
            time.sleep(.02)
        try:
            code = child.wait(timeout=1)
        except subprocess.TimeoutExpired:
            child.kill()
            code = child.wait(timeout=1)
    result = pin(args.output) if args.output.exists() else None
    value = {'schema': 'grpo31_epoch1_CPU_actual_receipt_v1',
             'finished_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
             'exit_code': code, 'reason': reason, 'wall_seconds': time.monotonic() - started,
             'observed_peak_child_RSS_bytes': peak,
             'child_rusage_peak_RSS_bytes': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024,
             'affinity': [45], 'math_threads': 1, 'AS_soft_hard_bytes': list(resource.getrlimit(resource.RLIMIT_AS)),
             'RSS_ceiling_bytes': 650 * 2**20, 'launch': pin(launch), 'CPU_plan': pin(args.plan),
             'output': result, 'log': pin(log), 'GPU_HTTP_framework_calls': 0}
    write(receipt, value)
    print(json.dumps({'receipt': pin(receipt), **value}), flush=True)
    if code:
        print(log.read_text()[-6000:])
        raise SystemExit(code)


if __name__ == '__main__':
    main()
