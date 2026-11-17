import hashlib,json,subprocess,time
from pathlib import Path
root=Path('/alex/gemma_swe_artifacts/e4b_competition_sft_20261108')
lab=Path('/home/kd/Desktop/proj/gemma_swe')
py=str(lab/'benchmarks/.venv/bin/python')
job=json.loads((root/'full-job-v5.json').read_text())
for rel,expected in job['source_pins'].items():
 assert hashlib.sha256((Path(job['sources'])/rel).read_bytes()).hexdigest()==expected,rel
assert not json.loads((lab/'grpo_workstation_lab/orchestration/state.json').read_text()).get('active_lab_jobs')
for proc in Path('/proc').glob('[0-9]*'):
 try:
  if str((proc/'cwd').resolve())=='/wdc/luxe/SwarmUI/dlbackend/ComfyUI' and b'main.py' in (proc/'cmdline').read_bytes():
   raise RuntimeError('Image worker still owns the GPU workflow; do not stop it')
 except (OSError,UnicodeError):pass
command=[py,str(lab/'benchmarks/training_perf/run.py'),'--label',job['label'],'--gpus','5','--timeout',str(job['cost_bound_seconds']),'--']+job['command']
(root/'full-launch-command-v5.json').write_text(json.dumps(command,indent=2)+'\n')
for stage in ('admission',):
 with (root/('gpu-queue-'+stage+'-v5.json')).open('w') as out:
  subprocess.run([py,str(lab/'benchmarks/training_perf/gpu_queue.py'),'status'],stdout=out,stderr=subprocess.STDOUT,timeout=30)
began=time.time()
with (root/'full-launch-v5.log').open('a') as log:
 result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
with (root/'gpu-queue-completion-v5.json').open('w') as out:
 subprocess.run([py,str(lab/'benchmarks/training_perf/gpu_queue.py'),'status'],stdout=out,stderr=subprocess.STDOUT,timeout=30)
(root/'full-launch-result-v5.json').write_text(json.dumps(dict(returncode=result.returncode,started=began,finished=time.time()),indent=2)+'\n')
raise SystemExit(result.returncode)
