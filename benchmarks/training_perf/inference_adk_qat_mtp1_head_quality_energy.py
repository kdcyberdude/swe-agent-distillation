"""Frozen native A/A or witnessed-MTP1 quality with APC and whole-controller energy."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from gpu_queue import UUIDS
from inference_adk_quality_energy import measure


def validate_head(spec):
    import hashlib
    from inference_adk_qat_mtp1_adk import validate_inputs
    config=json.loads((Path(spec['prepared'])/'run-config.json').read_text())
    flags=config['vllm_extra_args']
    expected=dict(head_dtype='float32',text_config=dict(head_dtype='float32'))
    if (flags.count('--hf-overrides')!=1 or json.loads(flags[flags.index('--hf-overrides')+1])!=expected
            or config['gpu_memory_utilization']!=.96):
        raise ValueError('Require the frozen native target-only nested FP32 head and memory96')
    evidence=spec['head_precision_evidence'];path=Path(evidence['retention'])
    if hashlib.sha256(path.read_bytes()).hexdigest()!=evidence['retention_sha256']:
        raise ValueError('Canonical-head model evidence changed')
    report=json.loads(path.read_text())
    if (report.get('passed') is not True or report.get('head_bytes_independently_verified') is not True
            or report['canonical_BF16_head']['bytes']!=805306368):
        raise ValueError('Require independently verified canonical BF16 head bytes')
    validate_inputs(spec)
    joint=json.loads(Path(spec['joint_MTP1_M32_witness']).read_text())
    if not all(row.get('canonical_head_bytes_and_target_route_verified') is True for row in joint['per_architecture']):
        raise ValueError('Require both matching actual MTP1 FP32-head runtime witnesses')


def worker(args):
    import inference_adk_qat_quality as original
    from inference_adk_qat_quality_apc import observe
    from inference_adk_qat_quality_benchmark_gate import PROTOCOL
    spec=json.loads(args.spec.read_text())
    if spec['quality']['mode']=='candidate':
        if spec['quality'].get('protocol')!=PROTOCOL:
            raise ValueError('Require the prospective original frozen-benchmark gate')
        validate_head(spec)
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
