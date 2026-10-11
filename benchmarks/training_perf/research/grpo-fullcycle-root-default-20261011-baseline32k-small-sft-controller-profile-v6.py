"""Default-off queued controller for a native small-SFT32K warmup/one-update fit control."""
import argparse
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
PREFIX = 'grpo-fullcycle-large-default-20261011-'
WORKER = HERE / 'grpo-fullcycle-root-default-20261011-baseline32k-small-sft-worker-profile-v6.py'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"GPU_calls":0,"dispatch":false}')
        return
    spec = importlib.util.spec_from_file_location('native_group_worker', WORKER)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    plan = worker.admission(worker.AP)
    worker.require(args.output is not None, 'Queue-owned output required')
    output = args.output.resolve()
    output.mkdir(exist_ok=False)
    worker.write(output / 'config.json', {'token': uuid.uuid4().hex})
    command = [str(worker.ROOT / 'benchmarks/.venv/bin/torchrun'), '--standalone',
               '--nproc-per-node=6', '--', str(WORKER), '--run', '--plan',
               str(worker.AP), '--output', str(output)]
    environment = os.environ.copy()
    worker.require(environment.get('CUDA_VISIBLE_DEVICES', '').split(',') == plan['GPU_UUIDs'],
                   'Queue must own the exact six GPU UUIDs')
    worker.require(environment.get('PYTORCH_ALLOC_CONF') == 'expandable_segments:True' and
                   not environment.get('PYTORCH_CUDA_ALLOC_CONF'), 'Exact GPU-resident expandable allocator control')
    environment['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    sys.path.insert(0, str(HERE.parent))
    from telemetry import Sampler
    began = time.monotonic()
    controller_pid = os.getpid()
    def terminate(signum, frame):
        raise InterruptedError('Queue terminated native controller: ' + str(signum))
    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    def parent_death():
        worker.require(ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) == 0
                       and os.getppid() == controller_pid, 'Exact bounded torchrun parent death')
    sampler = Sampler(output / 'telemetry.csv', plan['GPU_UUIDs'])
    with (output / 'torchrun.log').open('x') as log:
        process = subprocess.Popen(command, env=environment, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=parent_death)
        worker.write(output / 'launch.json', dict(command=command, plan_sha256=worker.sha(worker.AP),
                     controller_pid=os.getpid(), pid=process.pid))
        reason = 'completed'
        peak_aggregate_rss = 0
        try:
            while process.poll() is None:
                if time.monotonic() - began >= plan['cost']['controller_seconds']:
                    reason = 'timeout'
                    break
                # Aggregate RSS includes shared mmap pages conservatively.
                rss = 0
                for boot in output.glob('rank*.boot.json'):
                    record = worker.read(boot)
                    status = Path('/proc') / str(record['pid']) / 'status'
                    if status.exists():
                        for line in status.read_text().splitlines():
                            if line.startswith('VmRSS:'):
                                rss += int(line.split()[1]) * 1024
                peak_aggregate_rss = max(peak_aggregate_rss, rss)
                if rss > plan['cost']['host_max_ram_gib'] * 2**30:
                    reason = 'host_RSS_limit'
                    break
                time.sleep(.2)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)
            sampler.close()
    results = [worker.read(output / f'rank{i}.json')
               for i in range(6) if (output / f'rank{i}.json').exists()]
    passed = reason == 'completed' and process.returncode == 0 and len(results) == 6
    passed = passed and all(len(r['rows']) == 2 and r['rows'][1]['optimizer_step'] == 1 for r in results)
    worker.write(output / 'summary.json', dict(passed=passed, reason=reason,
                 exit_code=process.returncode, completed_ranks=len(results), peak_aggregate_rss_bytes=peak_aggregate_rss,
                 full_training_fit=passed, numerical_qualified=False, quality_qualified=False))
    worker.require(passed, 'Native group operation did not complete on all six ranks')


if __name__ == '__main__':
    main()
