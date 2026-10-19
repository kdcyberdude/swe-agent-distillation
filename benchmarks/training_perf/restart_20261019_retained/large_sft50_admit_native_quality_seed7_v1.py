"""Admit the prepared native control after GPU2 priority and resource guards."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,shutil,subprocess,sys,time
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_native_quality_run as worker
def read(p):return json.loads(Path(p).read_text())
def ref(p):
    with p.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(p),sha256=digest)
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
def available():return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
label='large-sft50-fresh-native-quality-seed7-20261019-v1';preceding=queue.DEFAULT_QUEUE/'jobs/large-sft50-GPU2-VJP-20261019-v1'
assert (preceding/'job.json').is_file() and (A/'GPU2_VJP_preflight_v1.json').is_file(),'Preserve already enqueued GPU2 arithmetic priority'
manifest=A/(label+'.manifest.json');plan=A/(label+'.plan.json');assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
began=time.monotonic();print(json.dumps(dict(PID=os.getpid(),label=label,MemAvailable_guard_GiB=208,poll_seconds=60)),flush=True)
while available()<208*2**30:
    assert time.monotonic()-began<900,'Prepared control retained;208GiB admission guard did not clear within900seconds'
    time.sleep(60)
worker.validate_plan(read(plan));job=read(manifest);queue.validate(job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));sample=queue.sample(queue.LAB)
memory=available();disk=shutil.disk_usage(A).free
admission=A/'native_quality_seed7_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,
    actual_owners_and_leases=sample,MemAvailable_bytes=memory,disk_free_bytes=disk,ports=subprocess.check_output(['ss','-ltn'],text=True),
    preceding_GPU2_job=ref(preceding/'job.json')))
assert not status['paused'] and memory>=208*2**30 and disk>=8*2**30
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
preflight=A/'native_quality_seed7_preflight_v1.json';write(preflight,dict(plan=ref(plan),manifest=ref(manifest),admission=ref(admission),admitter=ref(archive),
    prepared=ref(A/'native_quality_seed7_prepared_v1.json'),actual_training_environment_seed_replay=ref(A/'native_seed_actual_GPU_environment_CPU_replay_v1.json'),
    original_cost_and_memory_guards_unchanged=True,MFU_qualified=False,training_quality_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job)
print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),running=status['running'],pending=status['pending'],FIFO_preserved=True)),flush=True)
watch=H/'restart_20261019_retained/large_sft50_watch_native_quality_seed7_v1.py'
run=subprocess.run([sys.executable,str(watch)],cwd=R,timeout=21600)
assert run.returncode==0,'Inspect retained native-control watcher/reader failure; do not repeat successful GPU work'
