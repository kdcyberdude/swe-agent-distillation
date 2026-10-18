"""CPU-only FP64 reference and unchanged BF16-representation gate on actual captures."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from inference_adk_qat_attention_probe import IMAGE, sha


def worker(spec, output):
    import torch
    from inference_adk_qat_attention_numeric import audit as raw_audit
    from inference_adk_qat_bf16_budget import audit as represented_audit
    capture=Path('/capture')
    if sha(capture/'manifest.json')!=spec['capture_manifest_sha256']:
        raise ValueError('Original capture manifest changed')
    try:
        raw_audit(capture,output/'raw_FP64')
    except RuntimeError as error:
        if str(error)!='Original native attention fails the prospective FP64 limits':
            raise
    raw=json.loads((output/'raw_FP64/audit.json').read_text())
    represented=represented_audit(capture,output/'raw_FP64',output/'represented_BF16')
    if torch.cuda.is_initialized():raise ValueError('CPU reference initialized CUDA')
    (output/'completion.json').write_text(json.dumps(dict(
        original_raw_gate_passed=raw['passed'],representation_aware_gate_passed=represented['passed'],
        captured_tokens=spec['captured_tokens'],GPU_kernels_executed=False,
        raw_audit_sha256=sha(output/'raw_FP64/audit.json'),
        represented_audit_sha256=sha(output/'represented_BF16/audit.json'),
        scope='CPU FP64 reference of original represented Q/K/V; original raw failure retained. '
        'Apply exactly the predeclared V31 BF16 output-rounding budget, verifying unchanged raw errors. '
        'No candidate, model invocation, quality or performance claim.'),indent=2)+'\n')


def run(spec_path, output):
    spec=json.loads(spec_path.read_text())
    if any(sha(Path(p))!=digest for p,digest in spec['source_sha256'].items()):
        raise ValueError('Reference source or prospective contract changed')
    output=output.resolve()
    if not output.is_relative_to('/alex/gemma_swe_artifacts'):
        raise ValueError('Keep generated references on the artifact disk')
    output.mkdir(parents=True,exist_ok=False)
    name='gemma-qat-attention-reference-'+str(os.getpid())
    command=['docker','run','--rm','--name',name,'--network','none','--cpus','4',
        '--cpuset-cpus',','.join(map(str,sorted(os.sched_getaffinity(0)))),
        '--memory','16g','--memory-swap','16g','--env','NVIDIA_VISIBLE_DEVICES=void',
        '--env','CUDA_VISIBLE_DEVICES=','--env','OMP_NUM_THREADS=4','--env','MKL_NUM_THREADS=4',
        '--env','OPENBLAS_NUM_THREADS=4','--env','PYTHONDONTWRITEBYTECODE=1','--env','PYTHONPATH=/code',
        '--mount',f'type=bind,src={Path(__file__).parent},dst=/code,readonly',
        '--mount',f'type=bind,src={spec["capture"]},dst=/capture,readonly',
        '--mount',f'type=bind,src={spec_path.resolve()},dst=/spec.json,readonly',
        '--mount',f'type=bind,src={output},dst=/out','--entrypoint','/usr/bin/python3',IMAGE,
        '/code/'+Path(__file__).name,'--worker','--spec','/spec.json','--output','/out']
    (output/'launch.json').write_text(json.dumps(command,indent=2)+'\n')
    try:
        with (output/'reference.log').open('x') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=180,check=True)
    finally:
        subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=10)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true');parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.worker:worker(json.loads(args.spec.read_text()),args.output)
    else:run(args.spec,args.output)
