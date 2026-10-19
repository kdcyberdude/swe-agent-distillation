"""Repair one source-path alias after v1 stopped before GPU admission."""
import hashlib,json,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_attention_qualification as worker
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,data):
    with p.open('x') as file:file.write(json.dumps(data,indent=2,allow_nan=False)+'\n')
old_label='large-sft50-fresh-attention-20261019-v1';label='large-sft50-fresh-attention-20261019-v2'
assert not (queue.DEFAULT_QUEUE/'jobs'/old_label).exists() and not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
previous=read(A/(old_label+'.plan.json'));children=[read(row['path']) for row in previous['stage_plans']]
assert children[0]['source_sha256']==children[1]['source_sha256']
sources=dict(children[0]['source_sha256']);bad=[name for name in sources if not Path(name).is_relative_to(R)]
actual=Path(read(queue.DEFAULT_QUEUE/'jobs/large-sft50-fresh-global41-20261019-v1/worker/rank4.result.json')['fresh_global47_attention_capture']['path'])
assert bad==[str(actual)]
alias=R/'benchmarks/results'/actual.resolve().relative_to((R/'benchmarks/results').resolve())
assert alias.resolve()==actual.resolve() and alias.stat().st_ino==actual.stat().st_ino and alias.stat().st_dev==actual.stat().st_dev
digest=sources.pop(str(actual));assert sha(alias)==sha(actual)==digest;sources[str(alias)]=digest
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
repair=A/'fresh_attention_source_alias_repair_v2.json';write(repair,dict(failed_log=ref(A/'fresh_attention_prepare_v1.log'),
    original_controller=ref(A/(old_label+'.plan.json')),original_source_path=str(actual),repository_alias=str(alias),
    same_resolved_file_and_inode=True,unchanged_sha256=digest,failed_attempt_never_enqueued=True,GPU_work_repeated=False,
    arithmetic_inputs_and_policy_changed=False))
sources.update({str(archive):sha(archive),str(repair):sha(repair),str(H/'restart_20261019_retained/large_sft50_watch_fresh_attention_v2.py'):sha(H/'restart_20261019_retained/large_sft50_watch_fresh_attention_v2.py')})
stages=[]
for child,card in zip(children,(2,5),strict=True):
    assert child['physical_gpu']==card;updated={**child,'source_sha256':sources}
    assert all(updated[key]==value for key,value in child.items() if key!='source_sha256')
    worker.probe.validate_plan(updated);path=A/f'{label}.gpu{card}.plan.json';write(path,updated);stages.append(ref(path))
decision=previous['decision']+' V1stoppedbeforeenqueueonlybecauseoneactualcapturemanifestsourcepinused/alexratherthanrepositoryalias;v2bindsthesameinodeandSHAthroughauthorisedrepositoryresultssymlink. Allruntimeoperands/FP64gates/capsunchanged;noGPUproofrerun.'
controller_sources={**sources,**{row['path']:row['sha256'] for row in stages}}
plan={**previous,'stage_plans':stages,'source_sha256':controller_sources,'decision':decision};worker.validate_plan(plan)
path=A/(label+'.plan.json');write(path,plan)
job=dict(label=label,kind='diagnostic',gpus=list(range(6)),cpu_threads=2,worker_threads=2,max_ram_gib=12,timeout_seconds=550,
    environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},max_gpu_memory_mib={str(i):13*1024 for i in range(6)},
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--mode','controller','--plan',str(path),'--output','{output}'],
    source_sha256={**controller_sources,str(path):sha(path)},decision=decision)
queue.validate(job);manifest=A/(label+'.manifest.json');write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
admission=A/'fresh_attention_admission_v2.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,
    actual_owners_and_leases=owners,MemAvailable_bytes=available,disk_free_bytes=shutil.disk_usage(A).free,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and available>=20*2**30 and shutil.disk_usage(A).free>=16*2**30
preflight=A/'fresh_attention_preflight_v2.json';write(preflight,dict(manifest=ref(manifest),plan=ref(path),admission=ref(admission),
    source_alias_repair=ref(repair),CPU_validation=ref(A/'fresh_attention_qualification_CPU_validation_v1.json'),arithmetic_qualified=False,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job)
print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),running=status['running'],pending=status['pending'],FIFO_preserved=True)))
