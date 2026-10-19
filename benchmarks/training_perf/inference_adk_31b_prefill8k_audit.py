"""Finite CPU-only closure for the owned larger-prefill experiment; no successors."""
import argparse
import json
import os
from pathlib import Path
import runpy
import time

ROOT=Path(__file__).resolve().parents[2]
RECEIPT=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-request-isolated-pipeline-screen-20261018-v3/receipt.json'
AUDITOR=ROOT/'benchmarks/inference_records/performance/31b_mfu50_20261018/preparation/audit_prefill8k.py'


def budget_witness(rows):
    useful=[r for r in rows if r['total_tokens']]
    candidate=[r for r in useful if r['phase']=='isolated6']
    return dict(actual_budget_invariants=bool(useful) and all(r['token_budget']==(8192 if r['isolated'] else 2048)
        and r['total_tokens']<=r['token_budget'] for r in useful),
        actual8192_candidate_batches=sum(r['total_tokens']==8192 for r in candidate),
        actual_max_candidate_tokens=max((r['total_tokens'] for r in candidate),default=0))


def run(output):
    if os.environ.get('CUDA_VISIBLE_DEVICES','')!='':raise ValueError('CPU audit must own no GPUs')
    output.mkdir(parents=True,exist_ok=False);deadline=time.monotonic()+3500
    while not RECEIPT.exists():
        if time.monotonic()>=deadline:raise TimeoutError('Bounded8K parent wait')
        time.sleep(5)
    result=runpy.run_path(str(AUDITOR))['audit']()
    (output/'completion.json').write_text(json.dumps(dict(completed=True,short_screen_passed=result.get('short_screen_passed',False),
        full_quality_qualified=False,sustained_50pct_qualified=False,GPU_successors_admitted=0),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True,type=Path)
    run(parser.parse_args().output)
