"""CPU closure of the original native E2B read-only state control."""
import argparse
import json
import os
from pathlib import Path
import runpy

ROOT=Path(__file__).resolve().parents[2]
PREPARATION=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation'


def run(args):
    if os.environ.get('CUDA_VISIBLE_DEVICES','')!='':raise ValueError('State audit owns no GPUs')
    args.output.mkdir(parents=True,exist_ok=False)
    runpy.run_path(str(PREPARATION/'audit_e2b_native_state_control_v2.py'))
    result=json.loads((PREPARATION/'e2b_native_state_control_closed_audit_v2.json').read_text())
    if not result['completed']:raise ValueError('Native state control remains incomplete')
    (args.output/'completion.json').write_text(json.dumps(dict(completed=True,promoted=False,
        original_nine_responses_reproduced=result['exact_original_nine_response_control_reproduced'],
        GPU_successors_admitted=0,full_quality_qualified=False),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args())
