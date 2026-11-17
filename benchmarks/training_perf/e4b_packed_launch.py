"""User-invoked packed warm start. Importing or testing this file starts nothing."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import socket
import subprocess
import time


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def choose_checkpoint(root):
    candidates=sorted(Path(root).glob('step-*'),key=lambda p:int(p.name.split('-')[1]),reverse=True)
    for checkpoint in candidates:
        try:
            hashes=json.loads((checkpoint/'sha256.json').read_text())
            if hashes and all(sha(checkpoint/name)==digest for name,digest in hashes.items()):
                return checkpoint
        except (OSError,ValueError):
            continue
    raise ValueError('No complete, integrity-checked checkpoint exists')


def launch_command(plan):
    source=Path(plan['source']);out=Path(plan['output']);cache=out.parent.parent/'cache'/plan['run_id']
    old=Path('/alex/gemma_swe_artifacts/e4b_compaction_sft_20261106')
    env=dict(PYTHONPATH=str(old/'tensorboard-deps')+':'+str(old/'deps')+':/alex/gemma_swe_artifacts/e4b_distillation_20261106/deps',
             UV_CACHE_DIR='/tmp/e4b-audit-uv-cache',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',
             HF_HOME=str(cache/'huggingface'),UNSLOTH_COMPILE_LOCATION=str(cache/'unsloth'),
             UNSLOTH_DISABLE_STATISTICS='1',TOKENIZERS_PARALLELISM='false',WANDB_MODE='disabled',
             OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
    worker=[plan['uv'],'run','--offline','--no-project','--python',plan['python'],'python',
            str(source/'e4b_packed_lora.py'),'--data',plan['data'],'--output',plan['output'],
            '--warm-start',plan['checkpoint'],'--tensorboard-dir',plan['tensorboard'],
            '--epochs','2','--max-seconds',str(plan['max_seconds'])]
    if plan.get('resume'):
        worker+=['--resume',plan['resume']]
    leased=[plan['python'],str(Path(plan['lab'])/'benchmarks/training_perf/run.py'),
            '--label',plan['run_id'],'--gpus','5','--timeout',str(plan['timeout_seconds']),'--']+worker
    launch=['systemd-run','--user','--unit=e4b-'+plan['run_id'],'--working-directory='+plan['lab'],
            '--property=CPUQuota=800%','--property=MemoryMax=128G','--property=KillMode=control-group',
            '--property=TimeoutStopSec=300']
    for stage,property_name in [('admission','ExecStartPre'),('completion','ExecStopPost')]:
        launch+=['--property='+property_name+'='+plan['python']+' '+str(source/'e4b_packed_launch.py')+
                 ' queue '+str(out.parent.parent)+' '+plan['run_id']+' '+stage]
    return launch+['--setenv='+k+'='+v for k,v in env.items()]+leased


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=['start','resume','queue'])
    parser.add_argument('extra',nargs='*')
    args=parser.parse_args()
    if args.operation=='queue':
        root,label,stage=args.extra
        assert stage in ('admission','completion') and '/' not in label
        lab=Path('/home/kd/Desktop/proj/gemma_swe')
        with (Path(root)/(label+'-queue-'+stage+'.json')).open('w') as stream:
            subprocess.run([str(lab/'benchmarks/.venv/bin/python'),str(lab/'benchmarks/training_perf/gpu_queue.py'),
                            'status'],stdout=stream,stderr=subprocess.STDOUT,timeout=30)
        return
    if args.extra:parser.error('start/resume take no extra arguments')
    root=Path(__file__).resolve().parent.parent
    config=json.loads((root/'config.json').read_text())
    for relative,digest in config['source_sha256'].items():
        if sha(root/'source'/relative)!=digest:raise ValueError('Pinned training source changed: '+relative)
    for path,digest in config['launcher_sha256'].items():
        if sha(path)!=digest:raise ValueError('Shared GPU launcher changed: '+path)
    owners=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True,timeout=15)
    if config['gpu_uuid'] in owners:raise RuntimeError('The GPU is busy; rerun when its owner has released it')
    active=json.loads((Path(config['lab'])/'grpo_workstation_lab/orchestration/state.json').read_text()).get('active_lab_jobs')
    if active:raise RuntimeError('A lab workload owns the workstation lease')
    checkpoint=choose_checkpoint(config['warm_start_run'])
    stamp=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())
    plan=dict(config,run_id='e4b-packed-warm-'+stamp,source=str(root/'source'),checkpoint=str(checkpoint))
    if args.operation=='resume':
        candidates=[]
        for previous in (root/'runs').glob('*'):
            try:candidates.append(choose_checkpoint(previous))
            except ValueError:continue
        if not candidates:raise ValueError('No packed checkpoint exists; use start')
        latest=max(candidates,key=lambda p:p.stat().st_mtime)
        prior=json.loads((latest.parent/'manifest.json').read_text())
        plan.update(resume=str(latest),checkpoint=prior['warm_start'],run_id=latest.parent.name+'-resume-'+stamp,
                    tensorboard=prior['tensorboard_dir'])
    plan['output']=str(root/'runs'/plan['run_id'])
    plan.setdefault('tensorboard',str(root/'tensorboard'/plan['run_id']))
    if Path(plan['output']).exists():raise ValueError('Output exists; never overwrite training results')
    (root/'cache'/plan['run_id']).mkdir(parents=True)
    (root/'runs').mkdir(exist_ok=True)
    command=launch_command(plan)
    (root/('launch-'+plan['run_id']+'.json')).write_text(json.dumps(dict(plan=plan,command=command),indent=2)+'\n')
    (root/('command-'+plan['run_id']+'.sh')).write_text(shlex.join(command)+'\n')
    subprocess.run(command,check=True)
    tb_env='/alex/gemma_swe_artifacts/e4b_compaction_sft_20261106/tensorboard-deps'
    try:
        with socket.create_connection(('127.0.0.1',6008),timeout=1):
            pass
    except OSError:
        subprocess.run(['systemd-run','--user','--unit=e4b-packed-tensorboard-'+stamp,
            '--property=CPUQuota=100%','--property=MemoryMax=2G','--setenv=CUDA_VISIBLE_DEVICES=',
            '--setenv=PYTHONPATH='+tb_env,'--setenv=UV_CACHE_DIR=/tmp/e4b-audit-uv-cache',
            config['uv'],'run','--offline','--no-project','--python',config['python'],'python','-m','tensorboard.main',
            '--logdir_spec','previous:'+config['previous_tensorboard']+',packed:'+str(root/'tensorboard'),
            '--host','127.0.0.1','--port','6008','--load_fast=false','--reload_multifile=true'],check=False)
    print(json.dumps(dict(status='launched',run_id=plan['run_id'],warm_start=plan['checkpoint'],
                         output=plan['output'],tensorboard='http://127.0.0.1:6008/')))


if __name__=='__main__':main()
