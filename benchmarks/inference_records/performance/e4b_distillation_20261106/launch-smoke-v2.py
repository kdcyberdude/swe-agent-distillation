from pathlib import Path
import hashlib,json,shutil,subprocess,sys
root=Path('/home/kd/.codex/worktrees/agentic-inference-speed/gemma_swe')
lab=Path('/home/kd/Desktop/proj/gemma_swe')
state=Path('/alex/gemma_swe_artifacts/e4b_distillation_20261106')
pinned=state/'sources/e4b_distill_v2.py'
if pinned.exists():raise RuntimeError('Preserve the pinned worker')
shutil.copy2(root/'benchmarks/training_perf/e4b_distill.py',pinned)
command=['systemd-run','--user','--scope','--quiet','-p','MemoryMax=128G','-p','CPUQuota=800%',sys.executable,str(lab/'benchmarks/training_perf/run.py'),'--label','e4b-distill-smoke-20261106-b','--gpus','5','--timeout','1300','--',sys.executable,str(pinned),'--base','/alex/gemma_swe_artifacts/models/gemma-4-e4b-it-qat-w4a16-ct','--train',str(state/'windows-v2/train.jsonl'),'--validation',str(state/'windows-v2/validation.jsonl'),'--output',str(state/'smoke-v2'),'--max-steps','8','--max-seconds','1200','--effective-batch','4','--smoke-max-tokens','2048']
queue=[sys.executable,str(root/'benchmarks/training_perf/gpu_queue.py'),'status']
receipt={'source_sha256':hashlib.sha256(pinned.read_bytes()).hexdigest(),'command':command,'cost_bound':'Eight original-CT updates using <=2048-token, native-prefix-v2 external windows; one UUID-leased5090,128GiB/8CPU,1200s worker/1300s launcher.','decision':'Recheck gradients/export after confirmed serialization correction; no task-accuracy claim.','queue_admission':subprocess.run(queue,capture_output=True,text=True,check=True).stdout}
path=state/'smoke-v2-controller.json';path.write_text(json.dumps(receipt,indent=2)+'\n')
try:
 with (state/'smoke-v2-controller.log').open('w') as stream:result=subprocess.run(command,cwd=lab,stdout=stream,stderr=subprocess.STDOUT,timeout=1400)
 receipt['returncode']=result.returncode
finally:
 receipt['queue_completion']=subprocess.run(queue,capture_output=True,text=True,check=True).stdout
 path.write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
raise SystemExit(result.returncode)
