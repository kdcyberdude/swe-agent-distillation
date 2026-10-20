"""Frozen native A/A or witnessed-MTP1 quality with APC and whole-controller energy."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from gpu_queue import UUIDS
from inference_adk_quality_energy import measure


def worker(args):
    import inference_adk_qat_quality as original
    from inference_adk_qat_quality_apc import observe
    from inference_adk_qat_quality_benchmark_gate import PROTOCOL
    from inference_adk_qat_mtp1_adk import validate_inputs
    spec=json.loads(args.spec.read_text())
    if spec['quality']['mode']=='candidate':
        if spec['quality'].get('protocol')!=PROTOCOL:
            raise ValueError('Require the prospective original frozen-benchmark gate')
        validate_inputs(spec)
    elif spec['quality']['mode']=='reference':
        if spec['prospective_quality_diagnostic_reference']['replace_reference'] is not False:
            raise ValueError('A/A cannot lower or replace the original reference')
    else:raise ValueError('Unknown frozen quality mode')
    original.inputs(spec['quality'])
    original.run(args,functional_campaign=lambda config,directory:observe(spec,config,directory))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.worker:worker(args)
    else:
        if os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')!=UUIDS:
            raise ValueError('Require the actual queue lease of GPUs0-5')
        command=[sys.executable,'-B',str(Path(__file__).resolve()),'--worker',
                 '--spec',str(args.spec),'--output',str(args.output)]
        measure(lambda:subprocess.run(command,check=True),args.output.parent/'whole_job_energy',UUIDS)
