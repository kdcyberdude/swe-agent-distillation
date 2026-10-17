"""CPU closure of the reproducing E2B API/native state comparison."""
import argparse
import json
import os
from pathlib import Path
import runpy

ROOT=Path(__file__).resolve().parents[2]
PREPARATION=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation'


def run(args):
    if os.environ.get('CUDA_VISIBLE_DEVICES','')!='':raise ValueError('State comparison audit owns no GPUs')
    args.output.mkdir(parents=True,exist_ok=False)
    runpy.run_path(str(PREPARATION/'audit_e2b_API_state_control_v1.py'))
    result=json.loads((PREPARATION/'e2b_API_state_control_closed_audit_v1.json').read_text())
    if not result['completed']:raise ValueError('State comparison audit remains incomplete')
    (args.output/'completion.json').write_text(json.dumps(dict(completed=True,promoted=False,
        API_control_reproduced=result['API_control_reproduced'],state_comparison_complete=result['state_comparison_complete'],
        GPU_successors_admitted=0,full_quality_qualified=False),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args())
