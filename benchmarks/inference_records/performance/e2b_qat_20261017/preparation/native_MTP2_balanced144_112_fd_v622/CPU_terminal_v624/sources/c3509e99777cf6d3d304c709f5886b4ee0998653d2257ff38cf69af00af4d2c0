"""Queue a source-pinned closed-run retention audit without using a GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys


def run(script,output):
    base=Path(__file__).resolve().parents[1]/'inference_records/performance/e2b_qat_20261017'
    script=script.resolve()
    if script.parent!=base/'preparation' or not script.stem.startswith('retain_and_audit_v'):
        raise ValueError('Require an explicitly pinned audit in this QAT cohort')
    output.mkdir(exist_ok=False);sys.path.insert(0,str(script.parent))
    namespace=runpy.run_path(str(script),run_name='__main__');audit=namespace['audit']
    paths=[audit.RECORD/name for name in ['episode_evidence_index.json','context_occupancy_audit.json']]
    result=dict(completed=True,original_run=str(audit.RUN),record=str(audit.RECORD),
        artifacts={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        scope='Closed completed/partial attempts and actual context usage retained. No GPU, runtime cleanup, quality or performance promotion.')
    (output/'completion.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--script',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();run(args.script,args.output)
