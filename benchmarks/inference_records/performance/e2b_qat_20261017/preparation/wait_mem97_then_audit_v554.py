"""One-shot local receipt wait; submit only the prepared strict audit, without retries."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import time

ROOT=Path(__file__).resolve().parents[5]
PREP=Path(__file__).resolve().parent/'native_prefill32768_mem97_fd_v550'
QUEUE=ROOT/'benchmarks/results/training_perf/gpu_queue'


def read(path):
    return json.loads(path.read_text())


def write(path,value):
    with path.open('x') as stream:stream.write(json.dumps(value,indent=2)+'\n')


if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20))
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    manifest=read(PREP/'job.json');job=QUEUE/'jobs'/manifest['label']
    assert read(job/'job.json')==manifest
    write(PREP/'terminal_wait_v554.json',dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),
        GPU_label=manifest['label'],maximum_wait_seconds=7200,poll_seconds=5,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='One-shot local receipt wait spans existing FIFO plus original bounded GPU job. '
            'SCHED_IDLE/512MiB host process; no GPU queries, repeated source hashing, worker '
            'restart, priority change or qualification exception.'))
    deadline=time.monotonic()+7200
    while not (job/'receipt.json').exists() and time.monotonic()<deadline:time.sleep(5)
    if not (job/'receipt.json').exists():
        write(PREP/'postrun_dispatch_v554.json',dict(terminal_observed=False,CPU_enqueued=False,
            reason='Observation bound expired; inspect original handles without restarting work.'))
        raise SystemExit(2)
    receipt=read(job/'receipt.json')
    for source,target in [('launch.json','GPU_launch.json'),('receipt.json','GPU_receipt.json'),
        ('descriptor_admission.json','descriptor_admission.json')]:
        if (job/source).exists():shutil.copyfile(job/source,PREP/target)
    write(PREP/'queue_at_GPU_completion.json',read(QUEUE/'status.json'))
    if receipt['exit_code']!=0 or receipt['timed_out']:
        write(PREP/'postrun_dispatch_v554.json',dict(terminal_observed=True,CPU_enqueued=False,
            GPU_exit_code=receipt['exit_code'],reason='Original GPU execution failed; retain separately.'))
        raise SystemExit(1)
    cpu_path=PREP/'closure_job_v553.json';cpu=read(cpu_path)
    assert not (QUEUE/'jobs'/cpu['label']).exists()
    with (PREP/'enqueue_closure_v553.txt').open('x') as log:
        result=subprocess.run([str(ROOT/'benchmarks/.venv/bin/python'),'-B',
            str(ROOT/'benchmarks/training_perf/gpu_queue.py'),'enqueue',str(cpu_path)],
            stdout=log,stderr=subprocess.STDOUT,timeout=60)
    write(PREP/'postrun_dispatch_v554.json',dict(terminal_observed=True,GPU_exit_code=0,
        CPU_enqueued=result.returncode==0,enqueue_exit_code=result.returncode,CPU_label=cpu['label'],
        quality_qualified=False,sustained_MFU_qualified=False,
        scope='Execution success only; original positive validity/conservation and all remaining '
            'native memory/descriptor/source/retention/hardware/context/error gates must pass.'))
    result.check_returncode()
    print(json.dumps(dict(terminal_observed=True,CPU_enqueued=True,CPU_label=cpu['label'])))
