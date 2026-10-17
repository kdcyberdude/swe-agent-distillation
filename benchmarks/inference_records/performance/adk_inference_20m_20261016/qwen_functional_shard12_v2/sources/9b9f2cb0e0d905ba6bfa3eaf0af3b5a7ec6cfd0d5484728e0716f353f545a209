"""Queue-owned bounded container for one frozen paired functional shard."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import uuid

from gpu_queue import UUIDS
from inference_quality import datasets
from inference_mirage_functional import full_contract


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args,spec):
    full_contract(spec)
    if os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')!=UUIDS:raise ValueError('Reserve physical0–5 exclusively; exclude6')
    for key in ('prerequisite','policy'):
        if sha(Path(spec[key]))!=spec[key+'_sha256']:raise ValueError('Functional prerequisite changed')
    if not json.loads(Path(spec['prerequisite']).read_text())[spec['prerequisite_pass_key']]:raise ValueError('Complete short/model admission first')
    datasets(spec)
    for group in ('frozen','bundle'):
        for name,digest in spec[group+'_sha256'].items():
            if sha(Path(spec[group])/name)!=digest:raise ValueError('Frozen functional input changed')
    args.output.mkdir(parents=True,exist_ok=False)
    if spec.get('cache_seed'):
        seed=spec['cache_seed'];receipt=Path(seed['receipt']);provenance=Path(seed['provenance'])
        if (sha(receipt)!=seed['receipt_sha256'] or sha(provenance)!=seed['provenance_sha256'] or
                json.loads(receipt.read_text())['exit_code']!=0):raise ValueError('Reuse caches only from the closed successful control')
        previous=json.loads(provenance.read_text())['spec']
        if previous['image_id']!=spec['image_id'] or previous['bundle_sha256']!=spec['bundle_sha256']:
            raise ValueError('Cache runtime identity changed')
        for key in ('VLLM_CACHE_ROOT','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','FLASHINFER_WORKSPACE_BASE'):
            source=Path(seed['directory'])/key
            if source.is_dir():shutil.copytree(source,args.output/'cache'/key)
        (args.output/'cache_reuse.json').write_text(json.dumps(seed,indent=2)+'\n')
    name='adk-mirage-functional-'+uuid.uuid4().hex[:10]
    command=['docker','run','--rm','--name',name,'--gpus','"device=0,1,2,3,4,5"','--cpus','16','--memory','64g',
        '--shm-size','16g','-e','CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']),'-e','OMP_NUM_THREADS=1',
        '-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONPATH=/mirage:/reproduction/benchmarks/training_perf']
    mounts=[(spec['frozen'],'/reproduction/benchmarks/training_perf',True),(spec['bundle'],'/mirage',True),
        (str(args.spec.resolve()),'/spec.json',True),(str(args.output.resolve()),'/out',False)]
    paths=[spec['engine_config']['model'],spec['prerequisite'],spec['policy']]+[r['path'] for r in spec['datasets']]
    if spec['model']=='qwen':paths += [spec['qwen'][k] for k in ('prepare_completion','qualification_contract')]
    mounts += [(p,p,True) for p in dict.fromkeys(paths)]
    for source,target,readonly in mounts:command += ['--mount',f'type=bind,source={source},target={target}'+(',readonly' if readonly else '')]
    command += ['--entrypoint','/usr/bin/timeout',spec['image_id'],'--signal=TERM','--kill-after=15s','6900s','/usr/bin/python3',
        '/reproduction/benchmarks/training_perf/inference_mirage_functional.py','generate','--spec','/spec.json','--output','/out/generation','--shard',str(args.shard)]
    (args.output/'launch.json').write_text(json.dumps(dict(command=command,spec=spec),indent=2)+'\n')
    def terminated(signum,frame):raise SystemExit(128+signum)
    prior=signal.signal(signal.SIGTERM,terminated)
    try:subprocess.run(command,check=True,timeout=6960)
    finally:
        subprocess.run(['docker','rm','-f',name],check=False,timeout=30,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        signal.signal(signal.SIGTERM,prior)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path);parser.add_argument('--shard',type=int,required=True)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
