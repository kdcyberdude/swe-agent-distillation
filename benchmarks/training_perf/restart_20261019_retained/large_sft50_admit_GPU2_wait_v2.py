"""Resume the unchanged prepared diagnostic after its host-memory guard clears."""
import hashlib,json,shutil,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(H));import gpu_queue as queue
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
def available():return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
label='large-sft50-GPU2-waits-20261019-v1';manifest=A/(label+'.manifest.json');plan=A/(label+'.plan.json')
old=read(A/'GPU2_wait_admission_v1.json')
assert not old['queue_status']['paused'] and old['MemAvailable_bytes']<180*2**30 and old['disk_free_bytes']>=16*2**30
began=time.monotonic()
while available()<180*2**30:
    assert time.monotonic()-began<900,'Retain prepared files; host-memory admission did not clear within900seconds'
    time.sleep(60)
job=read(manifest);queue.validate(job)
assert job['label']==label and job['source_sha256'][str(plan)]==sha(plan)
assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));sample=queue.sample(queue.LAB)
memory=available();disk=shutil.disk_usage(A).free
admission=A/'GPU2_wait_admission_v2.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,
    actual_owners_and_leases=sample,MemAvailable_bytes=memory,disk_free_bytes=disk,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and memory>=180*2**30 and disk>=16*2**30
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
preflight=A/'GPU2_wait_preflight_v2.json';write(preflight,dict(manifest=ref(manifest),plan=ref(plan),admission=ref(admission),
    original_memory_guard_stop=ref(A/'GPU2_wait_admission_v1.json'),CPU_validation=ref(A/'GPU2_wait_CPU_validation_v1.json'),admitter=ref(archive),
    unchanged_180GiB_admission_guard=True,unchanged_manifest_and_plan_bytes=True,timing_excluded_from_promotion=True,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job)
print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),running=status['running'],pending=status['pending'],FIFO_preserved=True)))
