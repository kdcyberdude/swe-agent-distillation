"""Admit the prepared unchanged-arithmetic capture after the cheaper screens."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,shutil,subprocess,sys,time
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_GPU4_down_capture as worker
def read(p):return json.loads(Path(p).read_text())
def ref(p):
    with p.open('rb') as file:return dict(path=str(p),sha256=hashlib.file_digest(file,'sha256').hexdigest())
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
def available():return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
quality=read(A/'GPU24_quality_readout_v1.json');tiles=read(A/'GPU0_VJP_readout_v1.json')
assert quality['passed'] and quality['short_heldout_endpoint_passed'] and quality['matched_seed_and_two_update_identity_verified']
assert tiles['complete'] and tiles['native_FP64_and_zero_all_passed'] and not tiles['passed'] and all(not row['shortlisted'] for row in tiles['tiles'])
label='large-sft50-GPU4-down-capture-20261019-v2';assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
plan=A/(label+'.plan.json');manifest=A/(label+'.manifest.json');worker.validate_plan(read(plan));job=read(manifest);queue.validate(job)
began=time.monotonic();print(json.dumps(dict(PID=os.getpid(),label=label,MemAvailable_guard_GiB=180,poll_seconds=60)),flush=True)
while available()<180*2**30:
    assert time.monotonic()-began<1800,'Prepared capture retained;180GiB memory admission did not clear within1800seconds'
    time.sleep(60)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));sample=queue.sample(queue.LAB)
memory=available();disk=shutil.disk_usage(A).free
admission=A/'GPU4_down_capture_admission_v2.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=sample,
    MemAvailable_bytes=memory,disk_free_bytes=disk,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and memory>=180*2**30 and disk>=16*2**30
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
watch=H/'restart_20261019_retained/large_sft50_watch_GPU4_down_v2.py'
preflight=A/'GPU4_down_capture_preflight_v2.json';write(preflight,dict(plan=ref(plan),manifest=ref(manifest),admission=ref(admission),admitter=ref(archive),watcher=ref(watch),
    prepared=ref(A/'GPU4_down_capture_prepared_v2.json'),closed_short_quality=ref(A/'GPU24_quality_readout_v1.json'),rejected_RTX5090_screen=ref(A/'GPU0_VJP_readout_v1.json'),
    original_cost_and_memory_guards_unchanged=True,MFU_qualified=False,training_quality_qualified=False))
worker.validate_plan(read(plan));queue.enqueue(queue.DEFAULT_QUEUE,job)
print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),FIFO_preserved=True)),flush=True)
run=subprocess.run([sys.executable,str(watch)],cwd=R,timeout=21600)
assert run.returncode==0,'Inspect original capture/reader receipts; do not repeat successful GPU work'
