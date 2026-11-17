import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

root = Path('/home/kd/.codex/worktrees/agentic-inference-speed/gemma_swe')
lab = Path('/home/kd/Desktop/proj/gemma_swe')
state = Path('/alex/gemma_swe_artifacts/e4b_compaction_sft_20261106')
image = 'sha256:825ec35eb69b3c93537c481698ffaaef33443a4450b6a5a0e9a0be1ddda93cf9'
tag = sys.argv[1]
assert tag.isalpha() and tag.islower()
name = 'e4b-summary-teacher-pilot-' + tag
snapshot = state/('teacher-sources-' + tag)
output = state/('teacher-pilot-' + tag)
if '--worker' in sys.argv:
    command = ['docker','run','--rm','--name',name,'--gpus','device='+os.environ['CUDA_VISIBLE_DEVICES'],
        '--network','none','--cpus','12','--memory','96g','--memory-swap','96g','--shm-size','8g',
        '-e','CUDA_VISIBLE_DEVICES=0','-e','OMP_NUM_THREADS=4','-e','TOKENIZERS_PARALLELISM=false',
        '-e','HF_HUB_OFFLINE=1','-e','HF_HOME=/kaggle/working/cache/huggingface',
        '-e','VLLM_CACHE_ROOT=/kaggle/working/cache/vllm','-e','TRITON_CACHE_DIR=/kaggle/working/cache/triton',
        '-e','TORCHINDUCTOR_CACHE_DIR=/kaggle/working/cache/inductor','-e','CUDA_CACHE_PATH=/kaggle/working/cache/cuda',
        '-e','PYTHONDONTWRITEBYTECODE=1',
        '-v',str(snapshot)+':/reproduction:ro','-v',str(output)+':/kaggle/working',
        '-v',str(state/'corpus-v2')+':/corpus:ro',
        '-v','/alex/gemma_swe_artifacts/e4b_distillation_20261106/adk-tools.json:/fixtures/adk-tools.json:ro',
        '-v',str(state/'admission-inputs')+':/protected:ro',
        '-v','/alex/gemma_swe_artifacts/models/gemma-4-e4b-it-qat-w4a16-ct:/student:ro',
        '-v',str(lab/'models/gemma-4-31b-it-qat-w4a16-ct')+':/model:ro',
        '--entrypoint','/opt/adk/bin/python',image,'/reproduction/pilot.py']
    (output/'docker-command.json').write_text(json.dumps(command,indent=2))
    try:
        result = subprocess.run(command,timeout=2300)
    finally:
        subprocess.run(['docker','stop','-t','10',name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    raise SystemExit(result.returncode)

snapshot.mkdir(exist_ok=False)
output.mkdir(exist_ok=False)
assert (state/'corpus-v2/report.json').exists(), 'admitted corpus is not ready'
gate = state/'admission-inputs'
for source, target in [(lab/'data/tasks.jsonl', gate/'data/tasks.jsonl'),
                       (root/'benchmarks/task_ids.json', gate/'benchmarks/task_ids.json')]:
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        shutil.copyfile(source,target)
    assert target.read_bytes() == source.read_bytes()
shutil.copytree(root/'benchmarks/official_adk',snapshot/'official_adk',ignore=shutil.ignore_patterns('__pycache__'))
shutil.copytree(root/'benchmarks/sft_data',snapshot/'sft_data',ignore=shutil.ignore_patterns('__pycache__'))
shutil.copyfile('/tmp/e4b_teacher_pilot.py',snapshot/'pilot.py')
shutil.copyfile(__file__,snapshot/'controller.py')
queue = [sys.executable,str(root/'benchmarks/training_perf/gpu_queue.py'),'status']
receipt = dict(cost_bound='One exclusive5090,12CPU/96GiB,2400s. Two task-free HTTP checks and at most16external historical episodes. Tools never execute. Teacher uses FP8 KV with dynamic per-token/head scales; student settings unchanged.',
    decision='Verify actual HTTP budget handling,teacher fit and causal summary/resume production before full data conversion.',
    source_sha256={str(p.relative_to(snapshot)):hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.rglob('*') if p.is_file()},
    queue_admission=subprocess.check_output(queue,text=True))
command = [sys.executable,str(lab/'benchmarks/training_perf/run.py'),'--label','e4b-summary-teacher-pilot-' + tag,
           '--gpus','5','--timeout','2400','--',sys.executable,str(snapshot/'controller.py'),tag,'--worker']
try:
    with (state/('teacher-controller-' + tag + '.log')).open('w') as log:
        result = subprocess.run(command,cwd=lab,stdout=log,stderr=subprocess.STDOUT,timeout=2460)
    receipt['returncode'] = result.returncode
finally:
    subprocess.run(['docker','stop','-t','10',name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    receipt['queue_completion'] = subprocess.check_output(queue,text=True)
    (state/('teacher-controller-' + tag + '.json')).write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({k:v for k,v in receipt.items() if k!='source_sha256'}),flush=True)
