"""Bound the existing v4/current-v3 exact-word and decode-cost canary."""
import hashlib,json,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_marlin_weight_decode_probe_v4 as worker
from benchmarks.training_perf import large_sft_fresh_weight_probe as control,large_sft_marlin_weight_decode_v4_readout as reader
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,value):
    with Path(p).open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
label='large-sft50-current-decode-v4-20261020-v1';path=A/(label+'.plan.json');manifest=A/(label+'.manifest.json')
assert not path.exists() and not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
previous=A/'large-sft50-fresh-weight-20261019-v1.plan.json';old=read(previous);control.validate_plan(old)
for name,digest in old['source_sha256'].items():assert sha(name)==digest,('Control source drift',name)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
geometry=A/'decode_v4_CPU_geometry_v1.json';write(geometry,{**control.geometry(),**worker.candidate.geometry()})
why='Current actual GPU2 trace spends2.72s in11904v3 weight decodes. Screen existing64x128 v4 with unchanged all65536 BF16 scale words/all16nibbles, grouped/repeatedKV offsets and two actual checkpoint matrices on physicalGPU3/0, sequentially. Original CUDA native repack/independent raw decode must match every BF16 word; compare v4/current-v3 and retain native raw diagnostic. Prospective candidate/current<=.95 separately for each timed case, no cost gate relaxation. Three warm calls/twenty measured calls, original120sworker/1GiBGPU/8GiBhost/0updates/150squeue/2CPU1math/all0-5exclusive/no6. Reuse unchanged controls and source; CPU4 targeted checks first. No model or MFU admission from operation. Append FIFO; no full model exports. Cache32 failed OOM retained; do not retry unchanged or raise original caps.'
cost=A/'decode_v4_cost_review_v1.json';write(cost,dict(decision=why,review=ref(A/'first_principles_review_v165.json'),
    CPU_tests='4passed1.56s (decoder geometry/source inverse and original canary/readout gates)',worker_seconds=120,queue_seconds=150,
    GPU_cap_bytes=2**30,host_bound_GiB=8,updates=0,model_admitted=False,MFU_qualified=False))
paths={archive,geometry,cost,previous,Path(worker.__file__),Path(reader.__file__),H/'test_large_sft_marlin_weight_decode_v4.py',
    H/'test_large_sft_marlin_weight_decode_probe_v4.py',H/'restart_20261019_retained/large_sft50_watch_decode_v4_v1.py'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        p=Path(name).absolute()
        if p.is_file() and p.suffix=='.py' and p.is_relative_to(R) and not p.is_relative_to(R/'benchmarks/.venv'):paths.add(p)
sources={**old['source_sha256'],**{str(p):sha(p) for p in paths}}
plan=dict(devices=[3,0],worker_seconds=120,GPU_cap_bytes=2**30,host_bound_GiB=8,updates=0,
    marlin_CPU_geometry=ref(geometry),marlin_grouped_CPU_geometry=ref(geometry),checkpoint=old['checkpoint'],checkpoint_identity=old['checkpoint_identity'],
    Marlin_64x128_decoder_v4=True,maximum_decode_to_current_cost_ratio=.95,tested_decoder_source=ref(worker.candidate.__file__),
    current_decoder_source=ref(worker.current.__file__),source_sha256=sources,decision=why)
worker.validate_plan(plan);write(path,plan)
job=dict(label=label,kind='diagnostic',gpus=list(range(6)),cpu_threads=2,worker_threads=1,max_ram_gib=8,timeout_seconds=150,
    environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},max_gpu_memory_mib={str(i):3072 for i in range(6)},
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(path),'--output','{output}'],
    source_sha256={**sources,str(path):sha(path)},decision=why)
queue.validate(job);write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
admission=A/'decode_v4_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,
    actual_owners_and_leases=owners,MemAvailable_bytes=available,disk_free_bytes=shutil.disk_usage(A).free,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and available>=16*2**30 and shutil.disk_usage(A).free>=2**30
preflight=A/'decode_v4_preflight_v1.json';write(preflight,dict(plan=ref(path),manifest=ref(manifest),cost_review=ref(cost),admission=ref(admission),model_admitted=False,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job)
print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),FIFO_preserved=True)),flush=True)
run=subprocess.run([sys.executable,str(H/'restart_20261019_retained/large_sft50_watch_decode_v4_v1.py')],cwd=R,timeout=21600)
assert run.returncode==0,'Inspect retained GPU/reader failure; do not repeat successful GPU work'
