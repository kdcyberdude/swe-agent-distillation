"""Bounded parent for the exact six-rank gradient scheduling432 SFT worker; no self-admission."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'e2b-astra-gpu-gradient-validation-resume-20261011'
WORKER = HERE / (PREFIX + '-sustained432-worker-v1.py')


def worker_module():
    spec = importlib.util.spec_from_file_location('_gradient432_worker', WORKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def command(plan, output):
    return [str(HERE.parents[1] / '.venv/bin/torchrun'), '--standalone', '--nproc-per-node=6', '--',
            str(WORKER), '--run', '--plan', str(plan), '--cache-arm', 'av', '--output', str(output)]


def group_exists(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","GPU_calls":0,"framework_imports":0}')
        return
    worker = worker_module()
    plan = worker.admission(args.plan)
    worker.require(os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') == plan['uuids'], 'Exact six root-allocated UUIDs')
    worker.require(len(os.sched_getaffinity(0)) == 26, 'Original26 CPU allocation')
    for path, digest in plan['source_sha256'].items():
        worker.require(worker.sha(path) == digest, 'Frozen source changed: ' + path)
    args.output.mkdir(parents=True, exist_ok=True)
    receipt = args.output / 'gradient-controller.json'
    worker.require(not receipt.exists(), 'Fresh controller receipt')
    started = time.monotonic()
    child = subprocess.Popen(command(args.plan, args.output), start_new_session=True)
    timed_out = False
    try:
        try:
            code = child.wait(timeout=900)
        except subprocess.TimeoutExpired:
            timed_out = True
            code = None
    finally:
        if group_exists(child.pid):
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            if group_exists(child.pid):
                os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=10)
        closed = not group_exists(child.pid)
        value = dict(schema='e2b_gradient432_controller_v1', exit_code=child.returncode,
                     timed_out=timed_out, owned_process_group_closed=closed,
                     child_pid=child.pid, child_command=command(args.plan, args.output),
                     seconds=time.monotonic() - started, plan_sha256=worker.sha(args.plan),
                     controller_sha256=worker.sha(__file__), worker_sha256=worker.sha(WORKER),
                     automatic_promotion=False, inherited48_endpoint_quality=False)
        with receipt.open('x') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
    worker.require(not timed_out and code == 0 and closed, 'Child failed, timed out, or cleanup incomplete')


if __name__ == '__main__':
    main()
