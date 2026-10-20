"""Preserve the queued naming failure and prepare tested compatible audit aliases."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
PREP=HERE/'native_MTP2_P32768_CG640_mem97_wm3_RAM201_fd_v649'


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    with path.open('x') as stream:stream.write(json.dumps(value,indent=2)+'\n')


if __name__=='__main__':
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));signal.alarm(45)
    tests=HERE/'test_RAM201_audit_entrypoints_v660.py'
    env=dict(os.environ,PYTHONPATH=str(ROOT/'benchmarks/training_perf'),CUDA_VISIBLE_DEVICES='')
    result=subprocess.run([sys.executable,'-B',str(tests),'-v'],env=env,capture_output=True,text=True,timeout=30)
    with (PREP/'audit_alias_CPU_tests_v660.txt').open('x') as stream:stream.write(result.stdout+result.stderr)
    print(result.stdout+result.stderr);result.check_returncode()
    proof=dict(passed=True,tests=3,actual_existing_launcher_guard_exercised=True,
        original_success_and_failure_bodies_unchanged=True,original_queued_recipe_unchanged=True,
        reason='Queued CPU650 uses a script name outside the existing retain_and_audit_v prefix. '
               'Keep it immutable. New tiny accepted aliases delegate the exact original source '
               'and propagate all failures. No GPU repeat or guard relaxation.')
    write(PREP/'audit_entrypoint_correction_v660.json',proof)
    extra=[Path(__file__),tests,PREP/'audit_alias_CPU_tests_v660.txt',PREP/'audit_entrypoint_correction_v660.json']
    for version,old_version,kind,alias in [('660','650','closure','retain_and_audit_v660_RAM201.py'),
                                        ('661','651','failure','retain_and_audit_v661_RAM201_failure.py')]:
        old=json.loads((PREP/(kind+'_job_v'+old_version+'.json')).read_text())
        job=deepcopy(old);command=list(job['command']);command[command.index('--script')+1]=str(HERE/alias)
        job.update(label=f'adk-e2b-qat-MTP2-hostRAM201-{kind}-CPU-20261020-v{version}',command=command,
            source_sha256={**old['source_sha256'],**{str(path):sha(path) for path in [*extra,HERE/alias]}},
            decision=old['decision']+' Tested accepted-prefix alias only; original strict audit bodies '
                'and failure propagation unchanged. Original queued naming-failure attempt retained.')
        write(PREP/(kind+'_job_v'+version+'.json'),job)
