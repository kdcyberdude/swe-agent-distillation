import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

root=Path('/home/kd/.codex/worktrees/agentic-inference-speed/gemma_swe')
lab=Path('/home/kd/Desktop/proj/gemma_swe')
state=Path('/alex/gemma_swe_artifacts/e4b_compaction_sft_20261106')
snapshot=state/'e4b-summary-full-sources-v10'
output=state/'e4b-summary-full-v10'
image='sha256:825ec35eb69b3c93537c481698ffaaef33443a4450b6a5a0e9a0be1ddda93cf9'
name='e4b-summary-e4b-summary-full-v10'
if '--worker' in sys.argv:
    command=['docker','run','--rm','--name',name,'--gpus','device='+os.environ['CUDA_VISIBLE_DEVICES'],
        '--network','none','--cpus','12','--memory','96g','--memory-swap','96g','--shm-size','8g',
        '-e','CUDA_VISIBLE_DEVICES=0','-e','OMP_NUM_THREADS=4','-e','TOKENIZERS_PARALLELISM=false',
        '-e','HF_HUB_OFFLINE=1','-e','HF_HOME=/kaggle/working/cache/huggingface',
        '-e','VLLM_CACHE_ROOT=/kaggle/working/cache/vllm','-e','TRITON_CACHE_DIR=/kaggle/working/cache/triton',
        '-e','TORCHINDUCTOR_CACHE_DIR=/kaggle/working/cache/inductor','-e','CUDA_CACHE_PATH=/kaggle/working/cache/cuda',
        '-e','PYTHONDONTWRITEBYTECODE=1',
        '-v',str(snapshot)+':/reproduction:ro','-v',str(output)+':/kaggle/working',
        '-v',str(state/'corpus-task-anchor-v1')+':/corpus:ro','-v',str(state/'corpus-task-anchor-screen-v1')+':/screen-corpus:ro',
        '-v','/alex/gemma_swe_artifacts/e4b_distillation_20261106/adk-tools.json:/fixtures/adk-tools.json:ro',
        '-v',str(state/'admission-inputs')+':/protected:ro',
        '-v','/alex/gemma_swe_artifacts/models/gemma-4-e4b-it-qat-w4a16-ct:/student:ro',
        '-v','/alex/gemma_swe_artifacts/models/gemma-4-e4b-it-qat-w4a16-ct'+':/model:ro',
        '--entrypoint','/opt/adk/bin/python',image,'/reproduction/worker.py']
    (output/'docker-command.json').write_text(json.dumps(command,indent=2)+'\n')
    try:result=subprocess.run(command,timeout=14300)
    finally:subprocess.run(['docker','stop','-t','10',name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    raise SystemExit(result.returncode)
snapshot.mkdir(exist_ok=False);output.mkdir(exist_ok=False)
for name_ in ('official_adk','sft_data'):
    shutil.copytree(root/'benchmarks'/name_,snapshot/name_,ignore=shutil.ignore_patterns('__pycache__'))
shutil.copyfile(str(state/'summary-worker-v10.py'),snapshot/'worker.py')
shutil.copyfile(__file__,snapshot/'controller.py')
for name_ in ('e4b_normalize_corpus.py','e4b_finalize_corpus.py','e4b_collect_shards.py','e4b_fetch_sources.py'):
    source=Path('/tmp')/name_
    if source.exists():shutil.copyfile(source,state/name_)
queue=[sys.executable,str(root/'benchmarks/training_perf/gpu_queue.py'),'status']
receipt=dict(cost_bound='One exclusive5090,12CPU/96GiB,4hours;20episode family screen then2700external episodes across4CPU shards. No historical tool executes.',
    decision='Pilot proved native causal replay and teacher capacity; full admitted corpus is required for the authorized three-epoch rank32 LoRA cycle. Use the requested E4B summarizer with the official thinking4096 request settings; review generated summaries before full replay.',
    source_sha256={str(p.relative_to(snapshot)):hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.rglob('*') if p.is_file()},
    corpus_sha256={s:hashlib.sha256((state/'corpus-task-anchor-v1'/(s+'.jsonl')).read_bytes()).hexdigest() for s in ('train','validation')},
    queue_admission=subprocess.check_output(queue,text=True))
command=[sys.executable,str(lab/'benchmarks/training_perf/run.py'),'--label','e4b-summary-e4b-summary-full-v10',
    '--gpus','5','--timeout','14400','--',sys.executable,str(snapshot/'controller.py'),'--worker']
receipt['command']=command
receipt['summary_model']='gemma-4-e4b-it-qat-w4a16-ct'
receipt['model_config_sha256']=hashlib.sha256(Path('/alex/gemma_swe_artifacts/models/gemma-4-e4b-it-qat-w4a16-ct/config.json').read_bytes()).hexdigest()
try:
    with (state/'e4b-summary-full-controller-v10.log').open('w') as log:
        result=subprocess.run(command,cwd=lab,stdout=log,stderr=subprocess.STDOUT,timeout=14460)
    receipt['returncode']=result.returncode
finally:
    subprocess.run(['docker','stop','-t','10',name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    receipt['queue_completion']=subprocess.check_output(queue,text=True)
    (state/'e4b-summary-full-controller-v10.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({k:v for k,v in receipt.items() if k!='source_sha256'}),flush=True)

raise SystemExit(receipt.get('returncode',1))
