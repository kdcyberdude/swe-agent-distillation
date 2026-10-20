"""Admit seed11 native control after first-seed quality and its exact candidate."""
import hashlib,json,os,shutil,subprocess,sys,time,uuid
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_native_long_quality_run as worker,large_sft_fresh_native_long_quality_readout as reader
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def read(p):return json.loads(Path(p).read_text())
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
def available():return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
label='large-sft50-native-long-quality-seed11-20261020-v1';old_label='large-sft50-fresh-native-quality-seed7-20261019-v1'
assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
control=A/'async_sustained_seed11_readout_v1.json';proof=read(control)
assert proof['passed'] and proof['actual_GPU_execution_source_and_all_update_diagnostics_verified'] and proof['seed']==11 and proof['updates'] in (12,13)
prior_quality=A/'long_eval_seed7_readout_v1.json';assert read(prior_quality)['longer_heldout_endpoint_passed'],'Do not spend the second long native control before the first seed passes quality'
updates=proof['updates'];old=read(A/(old_label+'.plan.json'));worker.parent.validate_plan(old)
for path,digest in old['source_sha256'].items():assert sha(path)==digest,('Unreviewed original-source drift',path)
native2=read(A/'native_quality_seed7_readout_v1.json');assert native2['passed'] and native2['updates']==2
assert native2['peak_host_GiB']<25
candidate=queue.DEFAULT_QUEUE/'jobs/large-sft50-async-sustained-seed11-20261020-v1'
assert read(candidate/'receipt.json')['exit_code']==0
candidate_job=read(candidate/'job.json');candidate_plan=read(candidate_job['command'][candidate_job['command'].index('--plan')+1])
assert all(old[key]==candidate_plan[key] for key in ('checkpoint_identity','GPU_UUIDs','operation','inputs','expected_checkpoint_layer_scalar_sha256'))
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
why='The first longer seed7 quality endpoint passed the unchanged native held-out policy. Seed11 actual common600 and all source/work/counter/finite/replica/diagnostic checks have closed, but its held-out quality is unproven. One successful seed and operation FP64 checks cannot establish the requested multiple-seed quality. Admit ONE original-native seed11 control at the exact same12/13 actual updates, same220 initial CPU-audit adapter bytes/all60 scalars/QAT/rank32/natural6 masks/2027 targets/native FSDP/AVG6/clip1/Adam1e-5. Keep original common-native44/23repo/2850target scorer and policy. Native seed7 two-update actual743.969s and451.014s measured/24.281GiB host justify3300worker3360controller3390queue and64GiB host/80GiB admission guard for the same fixed state and geometry; actual seed11 runtime and cap still must close. Default22GiB Torch/24GiB board caps,26CPU4math/all0-5/no6. No optimized native arithmetic, CUPTI or frozen export; retain one shared adapter/Adam endpoint and six-board energy. CPU native-entry/reader guards and explicit two-seed initialization are reused. Root cost review must match actual completed candidate updates and seed. Append FIFO; quiet60s own-receipt watcher. No quality or MFU claim until the paired native score closes.'
cost=A/'native_long_seed11_cost_review_v1.json';write(cost,dict(schema='large_sft_fresh_native_long_quality_cost_review_v1',job_label=label,seed=11,
    measured_updates=updates,worker_seconds=3300,controller_seconds=3360,queue_seconds=3390,host_GiB=64,Torch_allocator_GiB_each=22,
    queue_GPU_cap_GiB_each=24,exclusive_GPUs=list(range(6)),closed_candidate_control=ref(control),
    measured_native_two_update_control=ref(A/'native_quality_seed7_readout_v1.json'),
    admit_one_original_native_control=True,original_training_arithmetic_unchanged=True,why_cheaper_evidence_is_insufficient=why,
    numerical_change_to_native=False,MFU_qualified=False,training_quality_qualified=False))
paths={prior_quality,archive,Path(worker.__file__),Path(reader.__file__),cost,control,candidate/'job.json',candidate/'receipt.json',
    A/'native_quality_seed7_readout_v1.json',H/'test_large_sft_fresh_native_long_quality.py',
    H/'restart_20261019_retained/large_sft50_watch_native_long_seed11_v1.py'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
sources={**old['source_sha256'],**{str(path):sha(path) for path in paths}}
path=A/(label+'.plan.json');manifest=A/(label+'.manifest.json')
plan={**old,'schema':'large_sft_fresh_native_long_quality_plan_v1','job_label':label,'plan_path':str(path),
    'queue_directory':str(queue.DEFAULT_QUEUE/'jobs'/label),'artifact_directory':str(A/label),'updates':updates,'seed':11,
    'native_quality_cost_review':ref(cost),'root_admission':dict(admitted=True,attempt_id=uuid.uuid4().hex),
    'cost':dict(worker_seconds=3300,controller_seconds=3360,host_max_ram_gib=64,allocator_bytes={str(rank):22*2**30 for rank in range(6)}),
    'source_sha256':sources,'decision':why}
worker.validate_plan(plan);write(path,plan)
job=read(queue.DEFAULT_QUEUE/'jobs'/old_label/'job.json');job.update(label=label,decision=why,max_ram_gib=64,timeout_seconds=3390,
    source_sha256={**sources,str(path):sha(path)})
job['command']=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(path),'--output','{output}']
queue.validate(job);write(manifest,job)
began=time.monotonic();print(json.dumps(dict(preparer_PID=os.getpid(),label=label,poll_seconds=60)),flush=True)
while available()<80*2**30:
    assert time.monotonic()-began<1800,'Prepared native control retained;80GiB admission guard did not clear'
    time.sleep(60)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
memory=available();disk=shutil.disk_usage(A).free
admission=A/'native_long_seed11_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners,
    MemAvailable_bytes=memory,disk_free_bytes=disk,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and memory>=80*2**30 and disk>=8*2**30
preflight=A/'native_long_seed11_preflight_v1.json';write(preflight,dict(plan=ref(path),manifest=ref(manifest),admission=ref(admission),cost_review=ref(cost),
    exact_candidate_completed_updates=updates,original_native_arithmetic_unchanged=True,MFU_qualified=False,training_quality_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job);print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),FIFO_preserved=True)),flush=True)
run=subprocess.run([sys.executable,str(H/'restart_20261019_retained/large_sft50_watch_native_long_seed11_v1.py')],cwd=R,timeout=21600)
assert run.returncode==0,'Inspect retained receipt/reader; do not repeat successful GPU work'
