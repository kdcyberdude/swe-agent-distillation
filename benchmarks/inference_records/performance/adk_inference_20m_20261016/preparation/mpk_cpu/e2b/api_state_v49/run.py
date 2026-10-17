"""Bound a native-only API state probe and always remove its labelled container."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

LABEL='adk-e2b-native-api-state-20261017-v49'
ROOT=Path('/home/kd/Desktop/proj/gemma_swe')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--spec-sha256',required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if hashlib.sha256(args.spec.read_bytes()).hexdigest()!=args.spec_sha256:raise ValueError('Frozen API state spec changed')
    spec=json.loads(args.spec.read_text())
    if spec['label']!=LABEL:raise ValueError('Only the bounded native API state probe')
    jobdir=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL
    job=json.loads((jobdir/'job.json').read_text())
    if job['gpus']!=list(range(6)) or Path(os.environ.get('TMPDIR','')).resolve()!=(jobdir/'tmp').resolve():raise PermissionError('Primary six-GPU queue only')
    def stopped(signum,frame):raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stopped)
    try:
        env=dict(os.environ,PYTHONPATH=str(ROOT/'benchmarks/training_perf'),PYTHONDONTWRITEBYTECODE='1')
        subprocess.run([sys.executable,str(args.spec.parent/'controller.py'),'--spec',str(args.spec),'--output',str(args.output)],check=True,timeout=620,env=env)
    finally:
        found=subprocess.check_output(['docker','ps','-aq','--filter','label=gemma_swe_inference_job='+LABEL],text=True,timeout=10).split()
        if found:subprocess.run(['docker','rm','-f',*found],check=True,timeout=20)


if __name__=='__main__':main()
