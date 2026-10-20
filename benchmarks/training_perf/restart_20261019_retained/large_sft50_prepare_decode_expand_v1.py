"""Bound the declared remaining-stage storage changes, then close one receipt."""
import hashlib,json,os,shutil,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_decode_expand_model as worker,large_sft_fresh_decode_expand_readout as reader,large_sft_whole_job_energy as whole
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,value):
    with Path(p).open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
def available():return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
label='large-sft50-decode-expand-model-20261020-v1';old_label='large-sft50-decode-reuse-model-20261020-v1'
assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
control=queue.DEFAULT_QUEUE/'jobs'/old_label;control_plan=A/(old_label+'.plan.json');control_readout=A/'decode_reuse_readout_v1.json'
plan=read(control_plan);worker.parent.validate_plan(plan)
for path,digest in plan['source_sha256'].items():assert sha(path)==digest,('Control source drift',path)
proof=read(control_readout);assert proof['passed'] and proof['all18_owned_gradient_words_exact'] and proof['all880_endpoint_words_exact']
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
why='Fresh exact31-cache decoder/reuse pilot50.794684MFU/51.94s preserves all18actual gradients and880adapter/Adam tensors at157.742GiBhost. GPU2packet-span sum fell to45.335s whileGPU4/GPU0 remain47.959/47.272s; spans include enqueue/waits, not isolated kernels. Reuse the same exact readonly lifetime-guarded frozen BF16 matrices on remaining slow stages: GPU0four matrices (.861GiB), GPU4eight (1.723GiB); keepGPU2same10 and othersnone. Enable original host-field lookahead on0/1/3/4/5, keeping the actual-closed GPU2 implementation; all use unchanged enqueue/slot/generation/document/readonly/event/retirement code. Same31activationcache sites/global47, v4decoder, row release/fullGPU5head, actualnativeworker/updatecode, 220adapters/AVG6/masks/clip/Adam, originalfinite/SHA/18files/880replicas/observer and22/28GiBcaps. Three new CPU wiring/source-inverse checks pass.34s, unchanged16 guard/lifetime checks reused. Everycard bound uses actual successful peakallocated/externalKV, onlyadded frozenmatrix bytes,192MiBnewlookahead and256MiBscratch; reservations remain unqualified until model. Actual GPU2allocation/selectedwords already qualified and unchanged. Component tests cannot establish pipeline cost/allocator fragmentation, so one original720worker780controller810queue164trainer/176queueRAM/26CPU2math two-update pilot. Require all18gradients/all880endpointwords exact; no training arithmetic or full frozen-weight exports. Newshort50.795 does not meet prior52.115 empirical long margin, so no600 admitted. AppendFIFO; quiet60s own-receipt wait, one post-receipt energy bracket, CPU reader then completion ownership check.'
cards=[]
for rank in range(6):
    old=read(control/f'worker/rank{rank}.result.json');added=0 if rank==2 else worker.RESIDENT_BY_RANK.get(rank,0);look=0 if rank==2 else 192*2**20
    row=dict(rank=rank,baseline_peak_allocated_bytes=old['peak_GPU_allocated_bytes'],external_KV_bytes=old['external_KV_physical_bytes'],added_resident_bytes=added,
        extra_lookahead_bytes=look,scratch_allowance_bytes=256*2**20,original_cap_bytes=(28 if rank in (0,1,5) else 22)*2**30)
    row['conditional_live_bytes']=row['baseline_peak_allocated_bytes']+row['external_KV_bytes']+added+look+256*2**20
    assert row['conditional_live_bytes']<row['original_cap_bytes'];cards.append(row)
memory=A/'decode_expand_memory_review_v1.json';write(memory,dict(control_plan=ref(control_plan),control_readout=ref(control_readout),
    selected_stems_by_rank={str(rank):list(selected) for rank,selected in worker.SELECTED_BY_RANK.items()},cards=cards,actual_model_memory_qualified=False,decision=why))
cost=A/'decode_expand_cost_review_v1.json';write(cost,dict(decision=why,memory_review=ref(memory),current_review=ref(A/'first_principles_review_v166.json'),
    CPU_tests='3passed0.34s;unchanged16parent_guard_checks_reused',historical_unique_CPU_tests=1249,
    worker_seconds=720,controller_seconds=780,queue_seconds=810,trainer_host_GiB=164,MFU_qualified=False))
paths={archive,Path(worker.__file__),Path(reader.__file__),cost,memory,control_plan,control_readout,control/'job.json',control/'receipt.json',H/'test_large_sft_fresh_decode_expand.py'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        p=Path(name).absolute()
        if p.is_file() and p.suffix=='.py' and p.is_relative_to(R) and not p.is_relative_to(R/'benchmarks/.venv'):paths.add(p)
sources={**plan['source_sha256'],**{str(p):sha(p) for p in paths}};path=A/(label+'.plan.json');manifest=A/(label+'.manifest.json')
plan.update(schema='large_sft_fresh_decode_expand_plan_v1',job_label=label,plan_path=str(path),queue_directory=str(queue.DEFAULT_QUEUE/'jobs'/label),
    artifact_directory=str(A/label),source_sha256=sources,decision=why,expanded_reuse_control_plan=ref(control_plan),expanded_reuse_control_readout=ref(control_readout),expanded_reuse_memory_review=ref(memory))
worker.validate_plan(plan);write(path,plan)
job=read(control/'job.json');job.update(label=label,decision=why,source_sha256={**sources,str(path):sha(path)})
job['command']=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(path),'--output','{output}']
queue.validate(job);write(manifest,job);began=time.monotonic()
print(json.dumps(dict(preparer_PID=os.getpid(),label=label,poll_seconds=60)),flush=True)
while available()<180*2**30:
    assert time.monotonic()-began<1800,'Prepared job retained; admission RAM guard did not clear'
    time.sleep(60)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
admission=A/'decode_expand_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners,
    MemAvailable_bytes=available(),disk_free_bytes=shutil.disk_usage(A).free,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and available()>=180*2**30 and shutil.disk_usage(A).free>=16*2**30
preflight=A/'decode_expand_preflight_v1.json';write(preflight,dict(plan=ref(path),manifest=ref(manifest),admission=ref(admission),cost_review=ref(cost),memory_review=ref(memory),MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job);print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),FIFO_preserved=True)),flush=True)
D=queue.DEFAULT_QUEUE/'jobs'/label
while not (D/'receipt.json').is_file():
    assert time.monotonic()-began<21600,'Receipt wait reached its six-hour bound'
    time.sleep(60)
receipt=read(D/'receipt.json');code=None
if receipt['exit_code']==0 and receipt['reason']=='completed':
    launch=read(D/'launch.json');inner=read(D/'worker/launch.json');summary=read(D/'worker/summary.json')
    assert launch['gpus']==receipt['gpus']==list(range(6)) and launch['job_sha256']==sha(D/'job.json')
    stop=whole.end_upper(inner,summary);delay=(stop-time.monotonic_ns())/1e9;assert delay<60
    if delay>0:time.sleep(delay+.01)
    tail=whole.snapshot(launch['uuids']);assert all(row['before_ns']>=stop for row in tail)
    write(A/'decode_expand_energy_tail_v1.json',dict(records=tail,job=ref(D/'job.json'),receipt=ref(D/'receipt.json'),inner_launch=ref(D/'worker/launch.json'),summary=ref(D/'worker/summary.json'),
        boot_id=launch['boot_id'],GPU_UUIDs=launch['uuids'],end_upper_ns=stop,helper=ref(H/'large_sft_whole_job_energy.py'),intervening_unrelated_work_only_widens_upper_bound=True,MFU_qualified=False))
    with (A/'decode_expand_reader_v1.log').open('x') as file:
        code=subprocess.run(['uv','run','--no-project','--python','/home/kd/anaconda3/bin/python','python',str(H/'large_sft_fresh_decode_expand_readout.py'),
            '--closed',str(D),'--output',str(A/'decode_expand_readout_v1.json')],cwd=R,stdout=file,stderr=subprocess.STDOUT,timeout=180).returncode
else:write(A/'decode_expand_energy_tail_failure_v1.json',dict(receipt=ref(D/'receipt.json'),reason='Failed GPU job; no successful energy claim'))
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
write(A/'decode_expand_completion_v1.json',dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners))
write(A/'decode_expand_watcher_v1.json',dict(receipt=receipt,reader_exit_code=code))
print(json.dumps(dict(complete=True,GPU_exit_code=receipt['exit_code'],reader_exit_code=code)),flush=True)
