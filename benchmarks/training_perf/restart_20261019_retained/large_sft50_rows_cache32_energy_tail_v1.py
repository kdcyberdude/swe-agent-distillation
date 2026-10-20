"""Quiet one-job post-receipt energy bracket; no periodic GPU polling."""
import hashlib,json,os,sys,time
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue/jobs'
sys.path.insert(0,str(R));from benchmarks.training_perf import large_sft_whole_job_energy as whole
def ref(p):
    with Path(p).open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(p),sha256=digest)
def read(p):return json.loads(Path(p).read_text())
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
label='large-sft50-rows-cache32-model-20261020-v1';directory=Q/label;began=time.monotonic()
write(A/'rows_cache32_energy_tail_start_v1.json',dict(PID=os.getpid(),source=ref(archive),helper=ref(H/'large_sft_whole_job_energy.py'),
    label=label,poll_seconds=60,wait_bound_seconds=21600,post_receipt_sample_only=True))
print(json.dumps(dict(PID=os.getpid(),label=label,post_receipt_sample_only=True)),flush=True)
while not (directory/'receipt.json').is_file():
    assert time.monotonic()-began<21600,'Keep retained job bytes; energy monitor reached its six-hour bound'
    time.sleep(60)
receipt=read(directory/'receipt.json')
if receipt['exit_code']!=0 or receipt['reason']!='completed':
    write(A/'rows_cache32_energy_tail_failure_v1.json',dict(receipt=ref(directory/'receipt.json'),reason='Failed job; no successful energy claim'))
else:
    job=read(directory/'job.json');launch=read(directory/'launch.json');inner=read(directory/'worker/launch.json');summary=read(directory/'worker/summary.json')
    assert launch['gpus']==job['gpus']==receipt['gpus']==list(range(6))
    assert launch['job_sha256']==ref(directory/'job.json')['sha256'] and launch['boot_id']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    stop=whole.end_upper(inner,summary);delay=(stop-time.monotonic_ns())/1e9;assert delay<60
    if delay>0:time.sleep(delay+.01)
    tail=whole.snapshot(launch['uuids']);assert all(row['before_ns']>=stop for row in tail)
    write(A/'rows_cache32_energy_tail_v1.json',dict(schema='large_sft_rows_cache32_energy_tail_v1',records=tail,
        job=ref(directory/'job.json'),receipt=ref(directory/'receipt.json'),inner_launch=ref(directory/'worker/launch.json'),summary=ref(directory/'worker/summary.json'),
        boot_id=launch['boot_id'],GPU_UUIDs=launch['uuids'],end_upper_ns=stop,source=ref(archive),helper=ref(H/'large_sft_whole_job_energy.py'),
        intervening_unrelated_work_only_widens_upper_bound=True,MFU_qualified=False,training_quality_qualified=False))
print(json.dumps(dict(complete=True,label=label,queue_exit_code=receipt['exit_code'])),flush=True)
