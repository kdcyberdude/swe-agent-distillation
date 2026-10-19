"""Finite CPU-only successor for the owned original near32K screen."""
import argparse
import json
import os
from pathlib import Path
import runpy
import time

ROOT=Path(__file__).resolve().parents[2]
RECEIPT=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-original-near32k-isolated-screen-20261018-v2/receipt.json'
AUDITOR=ROOT/'benchmarks/inference_records/performance/31b_mfu50_20261018/preparation/audit_long_context_v2.py'


def run(output,*,clock=time.monotonic,sleep=time.sleep):
    if os.environ.get('CUDA_VISIBLE_DEVICES','')!='':raise ValueError('CPU auditor must own no GPUs')
    output.mkdir(parents=True,exist_ok=False);deadline=clock()+3500
    while not RECEIPT.exists():
        if clock()>=deadline:raise TimeoutError('Bounded owned-screen wait expired; no GPU restart')
        sleep(5)
    report=runpy.run_path(str(AUDITOR))['audit']()
    (output/'completion.json').write_text(json.dumps(dict(completed=True,short_screen_passed=report['short_screen_passed'],
        full_quality_qualified=False,sustained_50pct_qualified=False,GPU_successors_admitted=0),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
