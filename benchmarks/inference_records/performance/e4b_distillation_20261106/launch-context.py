from pathlib import Path
import hashlib,json,subprocess,sys
root=Path('/home/kd/.codex/worktrees/agentic-inference-speed/gemma_swe')
lab=Path('/home/kd/Desktop/proj/gemma_swe')
state=Path('/alex/gemma_swe_artifacts/e4b_distillation_20261106')
pinned=state/'sources/e4b_distill.py'
command=['systemd-run','--user','--scope','--quiet','-p','MemoryMax=128G','-p','CPUQuota=800%',sys.executable,str(lab/'benchmarks/training_perf/run.py'),'--label','e4b-distill-context-20261106-a','--gpus','5','--timeout','1300','--',sys.executable,str(pinned),'--base','/alex/gemma_swe_artifacts/models/gemma-4-e4b-it-qat-w4a16-ct','--train',str(state/'context-probe-inputs/train.jsonl'),'--validation',str(state/'context-probe-inputs/validation.jsonl'),'--output',str(state/'context-probe'),'--max-steps','1','--max-seconds','1200','--effective-batch','4']
receipt={'source_sha256':hashlib.sha256(pinned.read_bytes()).hexdigest(),'command':command,'cost_bound':'One optimizer update over four natural full-prefix 8K/16K/24K/32K windows; 1200s worker /1300s launcher on one leased5090.','decision':'Establish actual context fit and gradients; short smoke cannot establish32K feasibility. Not task-accuracy evidence.'}
queue=[sys.executable,str(root/'benchmarks/training_perf/gpu_queue.py'),'status']
receipt['queue_admission']=subprocess.run(queue,capture_output=True,text=True,check=True).stdout
path=state/'context-controller.json'
path.write_text(json.dumps(receipt,indent=2)+'\n')
try:
 with (state/'context-controller.log').open('w') as stream:
  result=subprocess.run(command,cwd=lab,stdout=stream,stderr=subprocess.STDOUT,timeout=1400)
 receipt['returncode']=result.returncode
finally:
 receipt['queue_completion']=subprocess.run(queue,capture_output=True,text=True,check=True).stdout
 path.write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
raise SystemExit(result.returncode)
