"""Quiet one-shot terminal wait and strict prepared-audit dispatch for GPU541."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[5]
PREP = Path(__file__).resolve().parent/'native_prefill32768_mem98_fd_v541'
QUEUE = ROOT/'benchmarks/results/training_perf/gpu_queue'


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


if __name__ == '__main__':
    manifest = read(PREP/'job.json'); job = QUEUE/'jobs'/manifest['label']
    assert read(job/'job.json') == manifest
    launch = read(job/'launch.json')
    already_terminal = (job/'receipt.json').exists()
    if not already_terminal:
        os.kill(launch['pid'],0)
    assert not (PREP/'postrun_dispatch_v548.json').exists()
    for name, target in [('launch.json','GPU_launch.json'),('descriptor_admission.json','descriptor_admission.json')]:
        assert not (PREP/target).exists()
        shutil.copyfile(job/name,PREP/target)
    state = read(QUEUE/'status.json')
    write(PREP/'queue_at_terminal_observer_start.json',state)
    write(PREP/'terminal_wait_v548.json',dict(utc=datetime.now(timezone.utc).isoformat(),
        pid=os.getpid(),GPU_worker_pid=launch['pid'],live_handle_confirmed=not already_terminal,
        terminal_receipt_already_present=already_terminal,
        maximum_wait_seconds=1830,poll_seconds=5,one_shot=True,
        scope='Local quiet receipt wait only; no GPU queries, source rehash loop, retries, '
            'worker restarts, priority changes or gate relaxation.'))
    deadline = time.monotonic()+1830
    while not (job/'receipt.json').exists() and time.monotonic()<deadline:
        time.sleep(5)
    if not (job/'receipt.json').exists():
        write(PREP/'postrun_dispatch_v548.json',dict(terminal_observed=False,CPU_enqueued=False,
            reason='Bounded observation expired; inspect the original handle without restarting it.'))
        raise SystemExit(2)
    receipt = read(job/'receipt.json')
    shutil.copyfile(job/'receipt.json',PREP/'GPU_receipt.json')
    write(PREP/'queue_at_GPU_completion.json',read(QUEUE/'status.json'))
    if receipt['exit_code'] != 0 or receipt['timed_out']:
        write(PREP/'postrun_dispatch_v548.json',dict(terminal_observed=True,CPU_enqueued=False,
            GPU_exit_code=receipt['exit_code'],reason='GPU execution failed; retain and audit separately.'))
        raise SystemExit(1)
    cpu_manifest = PREP/'closure_job_v544.json'; cpu = read(cpu_manifest)
    assert not (QUEUE/'jobs'/cpu['label']).exists()
    with (PREP/'enqueue_closure_v544.txt').open('x') as log:
        result = subprocess.run([str(ROOT/'benchmarks/.venv/bin/python'),'-B',
            str(ROOT/'benchmarks/training_perf/gpu_queue.py'),'enqueue',str(cpu_manifest)],
            stdout=log,stderr=subprocess.STDOUT,timeout=60)
    write(PREP/'postrun_dispatch_v548.json',dict(terminal_observed=True,
        GPU_exit_code=receipt['exit_code'],CPU_enqueued=result.returncode==0,
        CPU_label=cpu['label'],enqueue_exit_code=result.returncode,
        quality_qualified=False,sustained_MFU_qualified=False,
        scope='Successful execution only. The original positive work validity, conservation, '
            'memory, descriptor, hardware/energy, errors/context and retention gates still must pass.'))
    result.check_returncode()
    print(json.dumps(dict(terminal_observed=True,CPU_enqueued=True,CPU_label=cpu['label'])))
