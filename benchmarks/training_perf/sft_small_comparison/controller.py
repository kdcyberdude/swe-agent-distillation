"""Bounded host controller with the existing exclusive leases and PM collectors."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parent/'sft_convergence')]
from gpu_queue import LAB, UUIDS, sample
from counters import Collectors
from telemetry import Sampler
from protocol import sha, write


def run(plan,output):
    output.mkdir(exist_ok=False)
    launch_path=output.parent/'launch.json'
    deadline=time.monotonic()+5
    while not launch_path.exists() and time.monotonic()<deadline:
        time.sleep(.02)
    launch=json.loads(launch_path.read_text())
    if launch['pid']!=os.getpid() or launch['uuids']!=UUIDS:
        raise ValueError('Exclusive six-GPU queue admission required')
    for path,digest in plan['source_sha256'].items():
        if sha(path)!=digest:
            raise ValueError('Pinned source changed: '+path)
    cores=sorted(os.sched_getaffinity(0))
    if len(cores)!=26:
        raise ValueError('26 CPU cores required')
    os.sched_setaffinity(0,cores[24:])
    collector=Collectors(output,UUIDS,LAB,cores[24:])
    sampler=Sampler(output/'telemetry.csv',UUIDS)
    process=None; receipt=dict(passed=False,closed=False)
    began=time.monotonic()
    try:
        command=[str(HERE.parents[1]/'.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',
                 str(HERE/'native.py'),'--output',str(output),'--candidate','bmm','--attention-cache','--repeats','1000']
        with (output/'trainer.log').open('x') as log:
            process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                preexec_fn=lambda:os.sched_setaffinity(0,cores[:24]))
            request=0
            while process.poll() is None:
                if time.monotonic()-began>1380:
                    raise TimeoutError('Native inclusive duration bound')
                path=output/f'pm-request-{request}.json'
                if path.exists():
                    snapshot=sample(LAB)
                    if snapshot['active_lab_jobs']:
                        raise ValueError('Competing lab job')
                    owners=[o['pid'] for g in snapshot['gpus'].values() for o in g['owners']]
                    collector.start(0,sorted(set(owners)))
                    write(output/f'pm-release-{request}.json',dict(passed=True))
                    request+=1
                if collector.processes:
                    collector.check()
                    # The measured loop ends at a complete update after900s.
                time.sleep(.1)
            if process.returncode:
                raise RuntimeError('Native training failed; retained trainer.log')
        receipt['collector_exit_codes']=collector.stop()
        if receipt['collector_exit_codes']!=[0]*6:
            raise ValueError('Native hardware counter finalization failed')
        receipt['passed']=True
    except BaseException as error:
        receipt.update(error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
    finally:
        if process and process.poll() is None:
            os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=15)
        collector.stop(failed=True)
        sampler.close()
        receipt.update(closed=True,wall_seconds=time.monotonic()-began,exit_code=process.returncode if process else None)
        write(output/'controller.json',receipt)
    return 0 if receipt['passed'] else 1


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();raise SystemExit(run(json.loads(a.plan.read_text()),a.output.resolve()))
