from pathlib import Path
import hashlib,json,subprocess,sys
root=Path('/home/kd/.codex/worktrees/agentic-inference-speed/gemma_swe')
lab=Path('/home/kd/Desktop/proj/gemma_swe')
state=Path('/alex/gemma_swe_artifacts/e4b_distillation_20261106')
wrapper=state/'sources/offload_probe.py'
receipt={'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [wrapper,state/'sources/e4b_distill.py']},'cost_bound':'Two bounded sequential probes, one UUID-leased5090,128GiB RAM/8CPU. First8shortupdates for state equivalence; then one natural8K/16K/24K/32K update. <=1200s each worker,1300s each launcher.','decision':'Try standard lossless saved-tensor CPU placement after retained SDPA OOM; no model/mask/kernel/optimizer changes. Independent short state check before context fit.'}
queue=[sys.executable,str(root/'benchmarks/training_perf/gpu_queue.py'),'status']
receipt['runs']=[]
try:
 for mode,steps,inputs,short in [('smoke',8,'windows',2048),('context',1,'context-probe-inputs',0)]:
  label='e4b-distill-offload-'+mode+'-20261106-a'
  command=['systemd-run','--user','--scope','--quiet','-p','MemoryMax=128G','-p','CPUQuota=800%',sys.executable,str(lab/'benchmarks/training_perf/run.py'),'--label',label,'--gpus','5','--timeout','1300','--',sys.executable,str(wrapper),'--base','/alex/gemma_swe_artifacts/models/gemma-4-e4b-it-qat-w4a16-ct','--train',str(state/inputs/'train.jsonl'),'--validation',str(state/inputs/'validation.jsonl'),'--output',str(state/('offload-'+mode)),'--max-steps',str(steps),'--max-seconds','1200','--effective-batch','4','--smoke-max-tokens',str(short)]
  row={'mode':mode,'queue_admission':subprocess.run(queue,capture_output=True,text=True,check=True).stdout,'command':command}
  receipt['runs'].append(row)
  path=state/'offload-controller.json';path.write_text(json.dumps(receipt,indent=2)+'\n')
  with (state/('offload-'+mode+'-controller.log')).open('w') as stream:result=subprocess.run(command,cwd=lab,stdout=stream,stderr=subprocess.STDOUT,timeout=1400)
  row['returncode']=result.returncode
  row['queue_completion']=subprocess.run(queue,capture_output=True,text=True,check=True).stdout
  if result.returncode:break
  if mode=='smoke':
   import torch
   from safetensors.torch import load_file
   control=load_file(str(state/'smoke-a/adapter/adapter_model.safetensors'))
   candidate=load_file(str(state/'offload-smoke/adapter/adapter_model.safetensors'))
   equal=control.keys()==candidate.keys() and all(torch.equal(control[k],candidate[k]) for k in control)
   receipt['short_adapter_exact_equal']=equal
   if not equal:break
finally:
 (state/'offload-controller.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
