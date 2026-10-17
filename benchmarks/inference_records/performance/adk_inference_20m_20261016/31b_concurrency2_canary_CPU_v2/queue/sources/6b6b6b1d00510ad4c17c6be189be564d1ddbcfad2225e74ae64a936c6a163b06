"""CPU successor for the bounded native31B concurrency canary; no GPU admission."""
import argparse
import json
import os
from pathlib import Path
import runpy

ROOT=Path(__file__).resolve().parents[2]
RECORDS=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016'
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-32k-concurrency2-canary-native030-20261017-v2'


def run(args):
    if os.environ.get('CUDA_VISIBLE_DEVICES','')!='':raise ValueError('CPU audit must own no GPUs')
    receipt=json.loads((JOB/'receipt.json').read_text());args.output.mkdir(parents=True,exist_ok=False)
    retain=runpy.run_path(str(RECORDS/'preparation/retain_inference_evidence.py'))['retain']
    try:
        if receipt['exit_code']!=0 or receipt['timed_out']:raise ValueError('Canary generation did not close successfully')
        runpy.run_path(str(RECORDS/'preparation/audit_31b_concurrency_canary_v2.py'))
        path=RECORDS/'preparation/31b_concurrency2_canary_closed_audit_v2.json';audit=json.loads(path.read_text())
        result=dict(completed=True,promoted=False,short_canary_passed=audit['short_canary_passed'],
            full_quality_qualified=False,independent_audit=str(path),completed_responses=audit['completed_responses'],
            GPU_successors_admitted=0,scope='Bounded B2 canary only. Longhistory/full1501/final600s remain unqualified; no automatic GPU successor.')
        (args.output/'completion.json').write_text(json.dumps(result,indent=2)+'\n');return result
    finally:
        retain(JOB,RECORDS/'31b_concurrency2_canary_v2/queue');location=JOB/'worker/campaign_location.json'
        if location.exists():retain(Path(json.loads(location.read_text())['directory']),RECORDS/'31b_concurrency2_canary_v2/run')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args())
