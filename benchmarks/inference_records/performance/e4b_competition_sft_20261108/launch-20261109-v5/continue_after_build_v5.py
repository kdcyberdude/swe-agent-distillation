"""Qualify the completed corpus, then start the authorized fresh two-epoch run."""
import gzip,hashlib,json,os,shutil,subprocess,time,traceback
from pathlib import Path
root=Path('/alex/gemma_swe_artifacts/e4b_competition_sft_20261108')
repo=Path('/home/kd/.codex/worktrees/agentic-inference-speed/gemma_swe')
lab=Path('/home/kd/Desktop/proj/gemma_swe')
py=str(lab/'benchmarks/.venv/bin/python')
uv=['/home/kd/.local/bin/uv','run','--offline','--no-project','--python',py,'python']
status=root/'pipeline-v5-status.json'
def save(**fields):
 temp=status.with_suffix('.tmp');temp.write_text(json.dumps(dict(updated=time.time(),**fields),indent=2)+'\n');temp.replace(status)
def image_alive():
 for p in Path('/proc').glob('[0-9]*'):
  try:
   if str((p/'cwd').resolve())=='/wdc/luxe/SwarmUI/dlbackend/ComfyUI' and b'main.py' in (p/'cmdline').read_bytes():return True
  except (OSError,UnicodeError):pass
 return False
def retain():
 destination=repo/'benchmarks/inference_records/performance/e4b_competition_sft_20261108/full-v5';destination.mkdir(parents=True,exist_ok=True)
 run=root/'native-replay-v5'
 for p in run.rglob('*'):
  if not p.is_file() or 'cache' in p.relative_to(run).parts or 'tmp' in p.relative_to(run).parts:continue
  rel=p.relative_to(run)
  if p.name in ('report.json','config.json','docker-command.json','manifest.json','summary-screen-reviewed.json','screen-quality.json') or p.name.endswith('.events.json.gz') or (p.suffix=='.json' and p.parent.name in ('train','validation')):
   out=destination/rel;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out)
  elif p.name in ('provider_calls.jsonl','actor-request-probes.jsonl') or p.suffix=='.log':
   out=destination/(str(rel)+'.gz');out.parent.mkdir(parents=True,exist_ok=True)
   with p.open('rb') as incoming,gzip.open(out,'wb') as outgoing:shutil.copyfileobj(incoming,outgoing)
 for name in ('full-job-v5.json','source-pins-full-v5.json','full-launch-command-v5.json','full-launch-result-v5.json','gpu-queue-admission-v5.json','gpu-queue-completion-v5.json','cpu-regression-v5.json','next-training-run.json'):
  if (root/name).exists():shutil.copyfile(root/name,destination/name)
 return destination
try:
 pins=json.loads((root/'pipeline-source-pins-v5.json').read_text())
 for name,expected in pins.items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected,name
 save(state='waiting_for_screen_review_and_full_replay',training_started=False)
 deadline=time.monotonic()+43500
 while not (root/'full-launch-result-v5.json').exists():
  if time.monotonic()>deadline:raise TimeoutError('Summary replay did not complete within its bound')
  time.sleep(20)
 result=json.loads((root/'full-launch-result-v5.json').read_text());assert result['returncode']==0,result
 report=json.loads((root/'native-replay-v5/report.json').read_text());assert report['status']=='complete',report['status']
 review=json.loads((root/'native-replay-v5/summary-screen-reviewed.json').read_text());assert review['proceed'] is True
 data=root/'replay-v5-full'
 save(state='curating_complete_replay',training_started=False)
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',UV_CACHE_DIR='/tmp/e4b-audit-uv-cache',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
 with (root/'curation-v5.log').open('w') as log:
  subprocess.run(uv+[str(root/'curate_dataset_v5.py'),str(root/'native-replay-v5/replay'),str(data)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=3600)
 save(state='checking_every_training_window_in_parallel',training_started=False)
 with (root/'final-quality-v5.log').open('w') as log:
  subprocess.run(uv+[str(root/'parallel_quality_v5.py'),str(data)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=14400)
 admission=json.loads((data/'training-admission.json').read_text());assert admission['status']=='passed'
 retained=retain();shutil.copyfile(data/'training-admission.json',retained/'training-admission.json');shutil.copyfile(data/'curation-report.json',retained/'curation-report.json')
 viewer=root/'final-viewer-v5';viewer.mkdir(exist_ok=False)
 for n in ('training_viewer.py','training_viewer.html'):shutil.copyfile(root/'sources-full-v5/sft_data'/n,viewer/n)
 viewer_command=['systemd-run','--user','--unit=e4b-final-example-viewer-20261109-v5','--property=CPUQuota=100%','--property=MemoryMax=3G','--setenv=CUDA_VISIBLE_DEVICES=','--setenv=HF_HUB_OFFLINE=1','--setenv=UV_CACHE_DIR=/tmp/e4b-audit-uv-cache']+uv+[str(viewer/'training_viewer.py'),'--data',str(data),'--manifest',str(data/'training-admission.json'),'--index',str(viewer/'index.sqlite3'),'--port','8768']
 subprocess.run(viewer_command,check=True)
 save(state='qualified_waiting_for_training_admission',training_started=False,dataset=admission['cohorts'],viewer='http://127.0.0.1:8768/')
 deadline=time.monotonic()+172800
 while True:
  owners=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True,timeout=15)
  active=json.loads((lab/'grpo_workstation_lab/orchestration/state.json').read_text()).get('active_lab_jobs')
  if 'GPU-1738707b-dfa6-96df-839a-a291d4272011' not in owners and not active and not image_alive():break
  if time.monotonic()>deadline:raise TimeoutError('GPU remained owned after dataset qualification; image services unchanged')
  time.sleep(30)
 with (root/'gpu-queue-training-admission-v5.json').open('w') as out:
  subprocess.run([py,str(lab/'benchmarks/training_perf/gpu_queue.py'),'status'],stdout=out,stderr=subprocess.STDOUT,check=True,timeout=30)
 with (root/'training-launch-v5.log').open('w') as log:
  subprocess.run(uv+[str(root/'launch_training_v4.py'),'start'],stdout=log,stderr=subprocess.STDOUT,check=True)
 plan=json.loads((root/'next-training-run.json').read_text())
 deadline=time.monotonic()+3600
 while not (Path(plan['output'])/'manifest.json').exists():
  active=subprocess.check_output(['systemctl','--user','is-active','e4b-sft-'+plan['run_id']+'.service'],text=True).strip()
  assert active in ('active','activating'),active
  if time.monotonic()>deadline:raise TimeoutError('Training worker did not publish its manifest within one hour')
  time.sleep(10)
 manifest=json.loads((Path(plan['output'])/'manifest.json').read_text());assert manifest['status']=='running',manifest['status']
 plan.update(status='training_running',training_started=True);plan['dataset'].update(status='qualified',cohorts=admission['cohorts']);(root/'next-training-run.json').write_text(json.dumps(plan,indent=2)+'\n')
 save(state='training_running',training_started=True,run_id=plan['run_id'],dataset=admission['cohorts'],output=plan['output'],tensorboard='http://127.0.0.1:6007/',viewer='http://127.0.0.1:8768/')
except BaseException as error:
 save(state='stopped_before_training_or_training_start_failed',training_started=False,error=type(error).__name__+': '+str(error),traceback=traceback.format_exc())
 try:retain()
 except Exception:pass
 raise
