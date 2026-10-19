"""Supervise an explicitly authorized recovery run with a root-disk floor."""
import argparse
import json
import os
from pathlib import Path
import runpy
import shutil
import signal
import sys
import threading


def run(spec_path, output):
    spec = json.loads(spec_path.read_text())
    scratch = Path(spec['prepared'])
    floor = spec['recovery_min_free_bytes']
    if not isinstance(floor, int) or floor < 450 * 2**30:
        raise ValueError('Recovery requires at least450GiB root free-space floor')
    if scratch.stat().st_dev != Path('/').stat().st_dev:
        raise ValueError('Recovery scratch must use the explicitly authorized root disk')
    if shutil.disk_usage(scratch).free < floor:
        raise ValueError('Root disk is already below the recovery free-space floor')
    stopped, exceeded = threading.Event(), threading.Event()

    def monitor():
        while not stopped.wait(1):
            free = shutil.disk_usage(scratch).free
            if free < floor:
                exceeded.set()
                (output.parent / 'recovery_disk_stop.json').write_text(json.dumps(dict(
                    reason='Recovery root free-space floor reached', available_bytes=free,
                    minimum_free_bytes=floor)) + '\n')
                os.kill(os.getpid(), signal.SIGTERM)
                return

    def stop(signum, frame):
        raise KeyboardInterrupt('Recovery worker stopped')

    previous_signal = signal.signal(signal.SIGTERM, stop)
    previous_argv = sys.argv
    worker = Path(__file__).with_name('inference_adk_qat_fork_run.py')
    sys.argv = [str(worker), '--spec', str(spec_path), '--output', str(output)]
    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        runpy.run_path(str(worker), run_name='__main__')
    finally:
        stopped.set()
        thread.join(timeout=3)
        sys.argv = previous_argv
        signal.signal(signal.SIGTERM, previous_signal)
    if exceeded.is_set():
        raise RuntimeError('Recovery disk guard aborted this run; do not qualify it')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.spec, args.output)
