"""Full original frozen quality campaign for the witnessed MTP2 serving policy."""
import argparse
import json
from pathlib import Path
import shutil

from inference_adk_qat_mtp_adk import validate_inputs
from inference_adk_qat_mtp2_fd_adk import validate_joint
from inference_adk_qat_quality import inputs
from inference_adk_qat_quality_benchmark_gate import PROTOCOL
from inference_adk_qat_quality_v2 import campaign
from inference_adk_qat_run import run


def validate(spec):
    if spec['quality'].get('protocol')!=PROTOCOL or spec['quality'].get('mode')!='candidate':
        raise ValueError('Require explicit prospective frozen-benchmark candidate protocol')
    validate_joint(spec)
    validate_inputs(spec,draft_tokens=2)
    inputs(spec['quality'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    spec=json.loads(args.spec.read_text())
    assert shutil.disk_usage('/alex/gemma_swe_artifacts').free>=24*2**30
    validate(spec)
    run(args,functional_campaign=lambda config,directory:campaign(spec,config,directory))
