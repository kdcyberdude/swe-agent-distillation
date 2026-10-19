"""Bounded CPU successor: wait for the owned natural canary, audit, retain, stop."""
import argparse
import json
import os
from pathlib import Path
import runpy
import time

ROOT=Path(__file__).resolve().parents[2]
RECEIPT=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-request-isolated-natural-canary-20261018-v1/receipt.json'
AUDITOR=ROOT/'benchmarks/inference_records/performance/31b_mfu50_20261018/preparation/audit_natural_canary.py'


def run(output,*,clock=time.monotonic,sleep=time.sleep):
    if os.environ.get('CUDA_VISIBLE_DEVICES','')!='':raise ValueError('CPU audit must own no GPUs')
    output.mkdir(parents=True,exist_ok=False)
    deadline=clock()+3500
    while not RECEIPT.exists():
        if clock()>=deadline:raise TimeoutError('Bounded canary wait; GPU parent remains independently owned')
        sleep(5)
    result=runpy.run_path(str(AUDITOR))['audit']()
    (output/'completion.json').write_text(json.dumps(dict(completed=True,canary_passed=result['canary_passed'],
        full_quality_qualified=False,sustained_50pct_qualified=False,GPU_successors_admitted=0),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True,type=Path)
    run(parser.parse_args().output)
