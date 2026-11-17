"""Start the qualified fresh run, or resume a checkpoint from this run only."""
import hashlib,json,os,shlex,subprocess,sys,time
from pathlib import Path
root=Path('/alex/gemma_swe_artifacts/e4b_competition_sft_20261108')
lab=Path('/home/kd/Desktop/proj/gemma_swe')
py=str(lab/'benchmarks/.venv/bin/python')
plan=json.loads((root/'next-training-run.json').read_text())
mode=sys.argv[1] if len(sys.argv)>1 else 'start'
assert mode in ('start','resume'),'Use start, or resume [checkpoint directory]'
assert (mode=='start' and len(sys.argv)==2) or (mode=='resume' and len(sys.argv) in (2,3))
for name,expected in plan['source_sha256'].items():
 assert hashlib.sha256((Path(plan['source_snapshot'])/name).read_bytes()).hexdigest()==expected,'Training source changed: '+name
for proc in Path('/proc').glob('[0-9]*'):
 try:
  if str((proc/'cwd').resolve())=='/wdc/luxe/SwarmUI/dlbackend/ComfyUI' and b'main.py' in (proc/'cmdline').read_bytes():
   raise RuntimeError('Image worker owns the GPU workflow; leave it running and wait')
 except (OSError,UnicodeError):pass
owners=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True,timeout=15)
if plan['resources']['gpu_uuid'] in owners:raise RuntimeError('The GPU has a compute owner; wait for it to release')
admission=Path(plan['dataset']['admission_manifest'])
assert admission.is_file(),'Dataset is not qualified yet'
assert json.loads(admission.read_text())['status']=='passed'
command=list(plan['training_command'])
output=Path(plan['output']);attempt=plan['run_id']
if mode=='resume':
 if len(sys.argv)==3:
  checkpoint=Path(sys.argv[2]).resolve()
 else:
  candidates=sorted((root/'runs').glob(plan['run_id']+'*/step-*'),key=lambda p:(int(p.name.split('-')[1]),p.stat().st_mtime),reverse=True)
  checkpoint=None
  for candidate in candidates:
   try:
    hashes=json.loads((candidate/'sha256.json').read_text())
    if hashes and all(hashlib.sha256((candidate/n).read_bytes()).hexdigest()==h for n,h in hashes.items()):
     checkpoint=candidate.resolve();break
   except (OSError,ValueError):continue
  assert checkpoint is not None,'No complete checkpoint exists for this run yet'
 assert checkpoint.is_relative_to((root/'runs').resolve()) and checkpoint.name.startswith('step-')
 assert checkpoint.parent.name.startswith(plan['run_id']), 'Checkpoint belongs to another dataset/run'
 for name,expected in json.loads((checkpoint/'sha256.json').read_text()).items():
  assert hashlib.sha256((checkpoint/name).read_bytes()).hexdigest()==expected,'Checkpoint changed: '+name
 attempt+='-resume-'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())
 output=root/'runs'/attempt;command[command.index('--output')+1]=str(output)
 command+=['--resume',str(checkpoint)]
assert not output.exists(),'This output already exists. Use resume with a retained checkpoint.'
if (lab/'benchmarks/results/training_perf'/attempt).exists():
 attempt+='-launch-'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())
cache=root/'run-caches'/attempt;cache.mkdir(parents=True,exist_ok=True)
old=Path('/alex/gemma_swe_artifacts/e4b_compaction_sft_20261106')
env=dict(PYTHONPATH=str(old/'tensorboard-deps')+':'+str(old/'deps')+':/alex/gemma_swe_artifacts/e4b_distillation_20261106/deps',
 HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',HF_HOME=str(cache/'huggingface'),
 UNSLOTH_COMPILE_LOCATION=str(cache/'unsloth'),UNSLOTH_DISABLE_STATISTICS='1',TOKENIZERS_PARALLELISM='false',
 WANDB_MODE='disabled',UV_CACHE_DIR='/tmp/e4b-audit-uv-cache',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
worker=['/home/kd/.local/bin/uv','run','--offline','--no-project','--python',py,'python']+command[1:]
leased=[py,str(lab/'benchmarks/training_perf/run.py'),'--label',attempt,'--gpus','5','--timeout',str(plan['resources']['launcher_timeout_seconds']),'--']+worker
unit='e4b-sft-'+attempt
launch=['systemd-run','--user','--unit='+unit,'--working-directory='+str(lab),
 '--property=CPUQuota=800%','--property=MemoryMax=128G','--property=KillMode=control-group','--property=TimeoutStopSec=300']
launch+=['--property=ExecStartPre='+py+' '+str(root/'record_queue_v5.py')+' '+attempt+' admission',
         '--property=ExecStopPost='+py+' '+str(root/'record_queue_v5.py')+' '+attempt+' completion']
launch+=['--setenv='+k+'='+v for k,v in env.items()]
launch+=leased
receipt=dict(unit=unit,mode=mode,command=command,lease_command=leased,launch_command=launch,environment=env,output=str(output),tensorboard=plan['tensorboard']['logdir'],admission_sha256=hashlib.sha256(admission.read_bytes()).hexdigest())
(root/('launch-'+attempt+'.json')).write_text(json.dumps(receipt,indent=2)+'\n')
(root/('command-'+attempt+'.sh')).write_text('# Exact systemd launch (shared GPU lease and required environment):\n'+shlex.join(launch)+'\n')
subprocess.run(launch,check=True)
print(json.dumps(dict(status='launched',unit=unit,output=str(output),tensorboard=plan['tensorboard']['logdir'],command_file=str(root/('command-'+attempt+'.sh')))),flush=True)
