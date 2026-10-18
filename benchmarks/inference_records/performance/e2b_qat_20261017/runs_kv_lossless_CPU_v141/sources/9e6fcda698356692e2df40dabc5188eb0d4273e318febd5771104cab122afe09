"""Read the protected original attention capture in a bounded CPU container."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from inference_adk_qat_attention_probe import IMAGE,sha


def run(spec_path,output):
    spec=json.loads(spec_path.read_text())
    if any(sha(p)!=digest for p,digest in spec['source_sha256'].items()):
        raise ValueError('CPU geometry source/input contract changed')
    output.mkdir(parents=True,exist_ok=False)
    scripts=Path(__file__).resolve().parent
    base=spec_path.resolve().parents[2]
    if base.name!='e2b_qat_20261017':raise ValueError('Require this source-pinned inference cohort')
    script=spec.get('worker_script','inference_adk_qat_attention_geometry.py')
    if script not in ('inference_adk_qat_attention_geometry.py','inference_adk_qat_kv_precision.py',
                      'inference_adk_qat_kv_lossless.py'):
        raise ValueError('Require one of the pinned CPU attention screens')
    name='gemma-qat-attention-geometry-'+str(os.getpid())
    command=['docker','run','--rm','--name',name,'--network','none','--cpus','4',
        '--cpuset-cpus',','.join(map(str,sorted(os.sched_getaffinity(0)))),
        '--memory','6g','--memory-swap','6g','--env','NVIDIA_VISIBLE_DEVICES=void',
        '--env','CUDA_VISIBLE_DEVICES=','--env','OMP_NUM_THREADS=4','--env','MKL_NUM_THREADS=4',
        '--env','OPENBLAS_NUM_THREADS=4','--env','PYTHONDONTWRITEBYTECODE=1',
        '--mount',f'type=bind,src={scripts},dst={scripts},readonly',
        '--mount',f'type=bind,src={base},dst={base},readonly',
        '--mount',f'type=bind,src={spec["capture"]},dst={spec["capture"]},readonly',
        '--mount',f'type=bind,src={output.resolve()},dst=/out','--entrypoint','/usr/bin/python3',IMAGE,
        str(scripts/script),'--spec',str(spec_path.resolve()),'--output','/out/result']
    (output/'launch.json').write_text(json.dumps(command,indent=2)+'\n')
    try:
        with (output/'CPU.log').open('x') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=110,check=True)
        result=json.loads((output/'result/completion.json').read_text())
        controls=(result.get('CPU_bit_controls_passed',False) and result.get('exhaustive_BF16_patterns')==65536
                  and all(row['exact'] for row in result['cases'])) if script=='inference_adk_qat_kv_lossless.py' else (
                  result['CPU_scalar_controls_passed'] and result['independent_FP64_oracle_matched'])
        if result['GPU_initialized'] or not controls:
            raise ValueError('CPU geometry controls failed')
    finally:subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=10)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();run(args.spec,args.output)
