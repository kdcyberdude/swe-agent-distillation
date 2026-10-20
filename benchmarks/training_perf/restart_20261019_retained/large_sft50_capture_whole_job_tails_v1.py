"""Quiet once-per-completed-job cumulative energy brackets, GPUs0-5 only."""
import hashlib,json,os,sys,time
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue/jobs'
sys.path.insert(0,str(R));from benchmarks.training_perf import large_sft_whole_job_energy as whole
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def read(p):return json.loads(Path(p).read_text())
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
labels=[f'large-sft50-{kind}-seed{seed}-20261020-v1' for seed in (7,11) for kind in ('async-sustained','native-long-quality','long-eval')]
pending=set(labels);began=time.monotonic();print(json.dumps(dict(PID=os.getpid(),poll_seconds=60,post_receipt_energy_samples_only=True)),flush=True)
write(A/'whole_job_tail_monitor_start_v1.json',dict(PID=os.getpid(),source=ref(archive),helper=ref(H/'large_sft_whole_job_energy.py'),
    labels=labels,poll_seconds=60,total_wait_bound_seconds=21600))
while pending:
    assert time.monotonic()-began<21600,'Retain completed samples; remaining job tail monitor reached six-hour bound'
    for label in sorted(pending):
        directory=Q/label;receipt=directory/'receipt.json'
        if not receipt.exists():continue
        closed=read(receipt)
        if closed['exit_code']!=0 or closed['reason']!='completed':
            write(A/(label+'.whole_job_tail_failure_v1.json'),dict(receipt=ref(receipt),reason='Failed run; no successful whole-job energy claim'))
            pending.remove(label);continue
        job=read(directory/'job.json');launch=read(directory/'launch.json');inner=read(directory/'worker/launch.json');summary=read(directory/'worker/summary.json')
        assert launch['gpus']==job['gpus']==closed['gpus']==list(range(6))
        assert launch['job_sha256']==sha(directory/'job.json') and launch['boot_id']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        stop=whole.end_upper(inner,summary);delay=(stop-time.monotonic_ns())/1e9
        assert delay<60,'Controller setup bracket exceeds60seconds; inspect actual timestamps'
        if delay>0:time.sleep(delay+.01)
        records=whole.snapshot(launch['uuids']);assert all(row['before_ns']>=stop for row in records)
        write(A/(label+'.whole_job_tail_v1.json'),dict(schema='large_sft_whole_job_energy_tail_v1',records=records,
            job=ref(directory/'job.json'),receipt=ref(receipt),inner_launch=ref(directory/'worker/launch.json'),summary=ref(directory/'worker/summary.json'),
            boot_id=launch['boot_id'],GPU_UUIDs=launch['uuids'],end_upper_ns=stop,source=ref(archive),helper=ref(H/'large_sft_whole_job_energy.py'),
            unrelated_intervening_work_only_widens_upper_bound=True,MFU_qualified=False,training_quality_qualified=False))
        pending.remove(label)
    if pending:time.sleep(60)
print(json.dumps(dict(complete=True,handled_terminal_jobs=len(labels),wall_seconds=time.monotonic()-began)),flush=True)
