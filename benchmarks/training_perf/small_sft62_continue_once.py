"""One bounded continuation of two named jobs; no availability polling or notices."""
from datetime import datetime, timezone
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import select
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
HELPERS = ROOT/'benchmarks/training_perf'
OUTPUT = ROOT/'benchmarks/results/training_perf/small_sft62_20261019'
QUEUE = ROOT/'benchmarks/results/training_perf/gpu_queue'


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def wait_receipt(directory, deadline):
    lib = ctypes.CDLL(None, use_errno=True)
    descriptor = lib.inotify_init1(0x800 | 0x80000)
    if descriptor < 0:
        raise OSError(ctypes.get_errno(), 'inotify_init1')
    try:
        if lib.inotify_add_watch(descriptor, str(directory).encode(), 0x100 | 0x80 | 0x8) < 0:
            raise OSError(ctypes.get_errno(), 'inotify_add_watch')
        path = directory/'receipt.json'
        while not path.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError('Bounded named-job continuation expired; do not restart a live job')
            select.select([descriptor], [], [], min(45, deadline-time.monotonic()))
            try:
                os.read(descriptor, 65536)
            except BlockingIOError:
                pass
        return read(path)
    finally:
        os.close(descriptor)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seconds', type=int, default=5400)
    a = p.parse_args()
    if not 1 <= a.seconds <= 5400:
        raise ValueError('At most90minutes for this single existing-job continuation')
    deadline = time.monotonic()+a.seconds
    state = dict(started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), phase='waiting_readout',
        purpose='After the existing CPU closure passes, enqueue exactly one600s performance-only run',
        GPU6_excluded=True, model_binary_exports=False, strict_milestone_qualified=False)
    path = OUTPUT/'continuation_once_v1.json'
    write(path, state)
    try:
        closed = QUEUE/'jobs/small-sft62-observer-screen-close-CPU-20261019-v1'
        receipt = wait_receipt(closed, deadline)
        result = read(closed/'worker/result.json') if receipt.get('exit_code') == 0 else {}
        if (receipt.get('exit_code') != 0 or not result.get('passed')
                or result.get('finite_replica_state_tensors') != 400 or result.get('records_per_update') != 142):
            raise ValueError('CPU screen closure did not pass; no600 run admitted')
        original = read(OUTPUT/'observer_screen_manifest_v1.json')
        job = dict(original)
        job['label'] = 'small-sft62-sustained600-20261019-v1'
        job['timeout_seconds'] = 980
        command = list(original['command'])
        i = command.index('--screen-updates')
        del command[i:i+2]
        job['command'] = command
        sources = {Path(name) for name in original['source_sha256']}
        sources.update((closed/'receipt.json', closed/'worker/result.json', closed/'worker/pytest.xml',
                        HELPERS/'small_sft62_continue_once.py', HELPERS/'small_sft62_screen_close.py'))
        job['source_sha256'] = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sources)}
        job['decision'] = ('Original142bracket/2ms screen and400finite state/100gradient replicas passed; '
            'one600s postwarm useful-FLOP/board-energy measurement including all10minutes and waits. '
            'Target62 against fixed2590246697959424usefulFLOPs/update and1124.1TF/s six-board peak. '
            '980s26CPU4math209GiBqueue/controller128GiB, all0-5exclusive/no6, original23/30GiB combined memory. '
            'No model/adapter/Adam binary exports. No denied PM retry. Hardware DRAM/PCIe bytes remain missing; '
            'fresh higherprecision, two-seed quality and wholejob evidence remain separate. '
            'Only one job; no automatic retries or optimization admission.')
        manifest = OUTPUT/'sustained600_manifest_v1.json'
        write(manifest, job)
        status = read(QUEUE/'status.json')
        write(OUTPUT/'sustained600_queue_at_enqueue_v1.json', status)
        if status.get('paused'):
            raise ValueError('Queue paused again; preserve marker and prepared manifest')
        subprocess.run([str(ROOT/'benchmarks/.venv/bin/python'), str(HELPERS/'gpu_queue.py'),
                        'enqueue', str(manifest)], check=True)
        state.update(phase='waiting_sustained', CPU_closure_passed=True, label=job['label'])
        write(path, state)
        finished = wait_receipt(QUEUE/'jobs'/job['label'], deadline)
        state.update(phase='terminal', receipt=finished)
        result_path = QUEUE/'jobs'/job['label']/'worker/throughput-energy-readout.json'
        if result_path.exists():
            report = read(result_path)
            state['throughput_all_windows_over_62_pct'] = report.get('throughput_all_windows_over_62_pct')
        state['finished_utc'] = datetime.now(timezone.utc).isoformat()
        write(path, state)
    except BaseException as error:
        state.update(phase='stopped', error=repr(error), stopped_utc=datetime.now(timezone.utc).isoformat())
        write(path, state)
        raise


if __name__ == '__main__':
    main()
