"""CPU successor: audit and retain the closed native31B B1 quality attempt."""
import argparse
import json
import os
from pathlib import Path
import runpy

ROOT=Path(__file__).resolve().parents[2]
RECORDS=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016'
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-32k-b1-api-functional-native030-20261016-v1'


def run(args):
    if os.environ.get('CUDA_VISIBLE_DEVICES','')!='':raise ValueError('CPU audit must own no GPUs')
    receipt=json.loads((JOB/'receipt.json').read_text())
    args.output.mkdir(parents=True,exist_ok=False)
    retain=runpy.run_path(str(RECORDS/'preparation/retain_inference_evidence.py'))['retain']
    try:
        if receipt['exit_code']!=0 or receipt['timed_out']:
            raise ValueError('Native quality generation did not close successfully')
        runpy.run_path(str(RECORDS/'preparation/audit_31b_b1_functional_closed_v1.py'))
        path=RECORDS/'preparation/31b_b1_functional_closed_audit_v1.json'
        audit=json.loads(path.read_text())
        result=dict(completed=True,promoted=False,full_quality_qualified=audit['full_quality_qualified'],
            full_corpus_complete=audit['full_corpus_complete'],unique_full_examples=audit['unique_full_examples'],
            independent_audit=str(path),GPU_successors_admitted=0,
            scope='Closed original nativeB1 policy only; no Mirage/final600s orall-model promotion. Retain failures and partials. No GPU successor admitted by this CPU audit.')
        (args.output/'completion.json').write_text(json.dumps(result,indent=2)+'\n')
        return result
    finally:
        retain(JOB,RECORDS/'31b_b1_functional_v1/queue')
        location=JOB/'worker/campaign_location.json'
        if location.exists():
            retain(Path(json.loads(location.read_text())['directory']),RECORDS/'31b_b1_functional_v1/run')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args())
