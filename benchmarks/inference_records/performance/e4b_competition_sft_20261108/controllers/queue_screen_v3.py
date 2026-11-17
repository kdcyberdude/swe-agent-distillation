"""Quiet bounded queue; never changes an image service or an existing GPU owner."""
import gzip,hashlib,json,shutil,subprocess,time
from pathlib import Path
root=Path('/alex/gemma_swe_artifacts/e4b_competition_sft_20261108')
job=json.loads((root/'queued-screen-v3.json').read_text())
status=root/'queue-status-v3.json'
repo=Path('/home/kd/Desktop/proj/gemma_swe')
worktree=Path('/home/kd/.codex/worktrees/agentic-inference-speed/gemma_swe')
py=repo/'benchmarks/.venv/bin/python'
def save(**kw):status.write_text(json.dumps(dict(updated=time.time(),job=job['label'],**kw),indent=2)+'\n')
def image_worker_alive():
 for p in Path('/proc').glob('[0-9]*'):
  try:
   if str((p/'cwd').resolve())!='/wdc/luxe/SwarmUI/dlbackend/ComfyUI':continue
   args=(p/'cmdline').read_bytes().decode().split('\x00')
   if 'main.py' in args and '--port' in args and args[args.index('--port')+1]=='7000':return True
  except (OSError,IndexError,UnicodeError):continue
 return False
def queue_receipt(stage):
 with (root/('legacy-queue-'+stage+'-v3.json')).open('w') as out:
  subprocess.run([str(py),str(repo/'benchmarks/training_perf/gpu_queue.py'),'status'],stdout=out,stderr=subprocess.STDOUT,timeout=20)
def retain_evidence():
 destination=worktree/'benchmarks/inference_records/performance/e4b_competition_sft_20261108/screen-v3'
 destination.mkdir(parents=True,exist_ok=True)
 run=root/'summary-screen-v3'
 for name in ('queued-screen-v3.json','source-pins-screen-v3.json','queue-status-v3.json','legacy-queue-admission-v3.json','legacy-queue-completion-v3.json'):
  if (root/name).is_file():shutil.copyfile(root/name,destination/name)
 for path in run.rglob('*'):
  if not path.is_file():continue
  relative=path.relative_to(run)
  if path.name in ('report.json','config.json','docker-command.json','manifest.json') or path.name.endswith('.events.json.gz') or (path.suffix=='.json' and path.parent.name in ('train','validation')):
   output=destination/relative;output.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,output)
  elif path.name in ('provider_calls.jsonl','actor-request-probes.jsonl') or path.name.startswith('vllm') and path.suffix=='.log':
   output=destination/(str(relative)+'.gz');output.parent.mkdir(parents=True,exist_ok=True)
   with path.open('rb') as src,gzip.open(output,'wb') as dst:shutil.copyfileobj(src,dst)
 return str(destination)
start=time.monotonic()
try:
 save(state='queued',reason='waiting for image worker and GPU compute owners to release; image generation stays running')
 while time.monotonic()-start<job['wait_bound_seconds']:
  owners=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True,timeout=10)
  lab=json.loads((repo/'grpo_workstation_lab/orchestration/state.json').read_text())
  if job['uuid'] not in owners and not lab.get('active_lab_jobs') and not image_worker_alive():
   for rel,expected in job['source_pins'].items():
    assert hashlib.sha256((Path(job['sources'])/rel).read_bytes()).hexdigest()==expected,'Pinned source changed: '+rel
   queue_receipt('admission')
   save(state='admitting',reason='no GPU/image owner; UUID lease launcher rechecks admission')
   command=[str(py),str(repo/'benchmarks/training_perf/run.py'),'--label',job['label'],'--gpus','5','--timeout',str(job['cost_bound_seconds']),'--']+job['command']
   with (root/'queue-launch-v3.log').open('a') as log:result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
   queue_receipt('completion')
   save(state='screen_finished' if result.returncode==0 else 'launch_or_screen_failed',returncode=result.returncode,
        output=str(root/'summary-screen-v3'),next_step='Review real E4B summaries/API acceptance before full replay; no training started')
   destination=retain_evidence()
   with status.open() as stream:final=json.load(stream)
   final['retained_evidence']=destination;status.write_text(json.dumps(final,indent=2)+'\n')
   break
  time.sleep(30)
 else:save(state='wait_expired',reason='GPU/image owner did not release within48hours; all existing services untouched')
except BaseException as e:
 save(state='failed',error=type(e).__name__+': '+str(e));raise
