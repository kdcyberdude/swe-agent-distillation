from pathlib import Path
import json,os,subprocess,sys,time
root=Path('/home/kd/.codex/worktrees/agentic-inference-speed/gemma_swe')
lab=Path('/home/kd/Desktop/proj/gemma_swe')
state=Path('/alex/gemma_swe_artifacts/e4b_distillation_20261106')
name='e4b-distillation-serve-20261106-a'
image='sha256:825ec35eb69b3c93537c481698ffaaef33443a4450b6a5a0e9a0be1ddda93cf9'
if '--worker' in sys.argv:
 uuid=os.environ['CUDA_VISIBLE_DEVICES']
 command=['docker','run','--rm','--name',name,'--gpus','device='+uuid,'--network','none','--cpus','8','--memory','64g','--memory-swap','64g','--shm-size','8g','-e','CUDA_VISIBLE_DEVICES=0','-e','OMP_NUM_THREADS=4','-e','OPENBLAS_NUM_THREADS=1','-e','MKL_NUM_THREADS=4','-e','HF_HUB_OFFLINE=1','-e','HF_HOME=/kaggle/working/cache/huggingface','-e','VLLM_CACHE_ROOT=/kaggle/working/cache/vllm','-e','TRITON_CACHE_DIR=/kaggle/working/cache/triton','-e','TORCHINDUCTOR_CACHE_DIR=/kaggle/working/cache/inductor','-e','CUDA_CACHE_PATH=/kaggle/working/cache/cuda','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(state/'serve-sources')+':/reproduction:ro','-v',str(state/'serve-probe')+':/kaggle/working','-v','/alex/gemma_swe_artifacts/models/gemma-4-e4b-it-qat-w4a16-ct:/model:ro','--entrypoint','/opt/adk/bin/python',image,'/reproduction/probe.py']
 (state/'serve-probe/docker-command.json').write_text(json.dumps(command,indent=2)+'\n')
 try:result=subprocess.run(command,timeout=1100)
 finally:subprocess.run(['docker','stop','-t','10',name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 raise SystemExit(result.returncode)
queue=[sys.executable,str(root/'benchmarks/training_perf/gpu_queue.py'),'status']
receipt={'cost_bound':'Task-free official-adapter loading and two <=32-token generations, one leased5090,8CPU/64GiB,1100s worker/1200s launcher.','decision':'CPU validation and dense training do not prove adapter compatibility with CT/vLLM.','queue_admission':subprocess.run(queue,capture_output=True,text=True,check=True).stdout}
command=[sys.executable,str(lab/'benchmarks/training_perf/run.py'),'--label','e4b-distill-serve-20261106-a','--gpus','5','--timeout','1200','--',sys.executable,__file__,'--worker']
receipt['command']=command
path=state/'serve-controller.json';path.write_text(json.dumps(receipt,indent=2)+'\n')
try:
 with (state/'serve-controller.log').open('w') as stream:result=subprocess.run(command,cwd=lab,stdout=stream,stderr=subprocess.STDOUT,timeout=1250)
 receipt['returncode']=result.returncode
finally:
 subprocess.run(['docker','stop','-t','10',name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 receipt['queue_completion']=subprocess.run(queue,capture_output=True,text=True,check=True).stdout
 path.write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
raise SystemExit(result.returncode)
