"""Prepare and admit one native held-out score of the closed two-card endpoint."""
import hashlib,json,shutil,subprocess,sys,uuid
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_retained_quality as worker,large_sft_fresh_retained_quality_readout as reader
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
label='large-sft50-GPU24-quality-seed7-20261019-v1';native_label='large-sft50-fresh-native-quality-seed7-20261019-v1'
pilot=queue.DEFAULT_QUEUE/'jobs/large-sft50-GPU24-VJP-model-20261019-v1';native=queue.DEFAULT_QUEUE/'jobs'/native_label
assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
proof=read(A/'GPU24_VJP_model_readout_v1.json');control=read(A/'native_quality_seed7_readout_v1.json')
assert proof['passed'] and proof['all_three_actual_updates_finite_and_identical_across_ranks'] and proof['updates']==2
assert control['passed'] and control['seed']==7 and control['updates']==2 and control['closed_original_native_control_complete']
old=read(A/(native_label+'.plan.json'));endpoint=pilot/'worker';metadata=endpoint/'rank0.training-state.json';payload=endpoint/'rank0.training-state.safetensors'
actual=reader.native_reader.payload(endpoint,read(metadata),2)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
why='The current two-card model is finite and replica-identical at49.601095percent short usefulMFU. Fixed FP64 operation checks do not establish its trained held-out endpoint. Score the already retained exact two-update seed7 adapter using unchanged original-native forward/scorer and original44example23repo2850target fixed policy, pair against the fresh original-native seed7 update2 control. No training repeated, no optimizer updates and no frozen weight export. Fresh native training+evaluation peak24.280941GiB justifies an explicit64GiB evaluation host cap and80GiB admission guard; this new bounded evaluation does not revise the completed native job budget. Default native allocator22GiB and total-board24GiB caps perGPU. One evaluator maximum600worker630controller660queue,26CPU4math,all0-5exclusive/no6. Preserve FIFO and all diagnostics. This short screen cannot qualify longer/multiple-seed training or600second performance.'
cost=A/'GPU24_quality_cost_review_v1.json';write(cost,dict(schema='large_sft_retained_quality_cost_v1',decision=why,
    measured_native_peak_host_GiB=control['peak_host_GiB'],native_control=ref(A/'native_quality_seed7_readout_v1.json'),candidate_control=ref(A/'GPU24_VJP_model_readout_v1.json'),
    worker_seconds=600,controller_seconds=630,queue_seconds=660,host_GiB=64,MemAvailable_guard_GiB=80,Torch_allocator_GiB_each=22,queue_GPU_cap_GiB_each=24,
    quality_policy=reader.quality.POLICY,updates=0,model_export_policy='none_evaluation_only',MFU_qualified=False,training_quality_qualified=False))
validation=A/'GPU24_quality_CPU_validation_v1.json';write(validation,dict(original_evaluator_tests='4passed (part of10passed2.13s)',
    paired_reader_tests='7passed',exact_payload=actual,CPU_only=True,GPU_admitted=False))
paths={archive,Path(worker.__file__),Path(reader.__file__),cost,validation,metadata,payload,A/'GPU24_VJP_model_readout_v1.json',A/'native_quality_seed7_readout_v1.json',
    H/'test_large_sft_retained_quality.py',H/'test_large_sft_fresh_retained_quality_readout.py',H/'restart_20261019_retained/large_sft50_watch_GPU24_quality_v1.py'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
sources={**old['source_sha256'],**{str(path):sha(path) for path in paths}}
for path,digest in sources.items():assert sha(path)==digest,('Unreviewed source drift',path)
path=A/(label+'.plan.json')
plan=dict(schema='large_sft_retained_common_native_quality_plan_v1',job_label=label,plan_path=str(path),queue_directory=str(queue.DEFAULT_QUEUE/'jobs'/label),artifact_directory=str(A/label),
    mode='evaluation_only',attention='common_native',updates=0,minimum_seconds=0,evaluation_seed=7,GPU_UUIDs=old['GPU_UUIDs'],operation=old['operation'],
    checkpoint_identity=old['checkpoint_identity'],expected_checkpoint_layer_scalar_sha256=old['expected_checkpoint_layer_scalar_sha256'],
    inputs=old['inputs'],quality_fixture=old['quality_fixture'],root_admission=dict(admitted=True,attempt_id=uuid.uuid4().hex),
    candidate_job=str(pilot),native_control_job=str(native),quality_qualification_user_decision=old['quality_qualification_user_decision'],
    retained_state=dict(metadata=ref(metadata),payload=ref(payload),adapter_sha256=actual['adapter_sha256'],completed_measured_updates=2),
    cost=dict(worker_seconds=600,controller_seconds=630,host_max_ram_gib=64,allocator_bytes={str(rank):22*2**30 for rank in range(6)}),
    model_export_policy='none_evaluation_only',source_sha256=sources,decision=why)
worker.validate_plan(plan);write(path,plan)
job=dict(label=label,kind='performance',gpus=list(range(6)),cpu_threads=26,worker_threads=4,max_ram_gib=64,timeout_seconds=660,
    max_gpu_memory_mib={str(rank):24*1024 for rank in range(6)},environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8','PYTORCH_ALLOC_CONF':'','PYTORCH_CUDA_ALLOC_CONF':''},
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(path),'--output','{output}'],source_sha256={**sources,str(path):sha(path)},decision=why)
queue.validate(job);manifest=A/(label+'.manifest.json');write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));sample=queue.sample(queue.LAB)
memory=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024;disk=shutil.disk_usage(A).free
admission=A/'GPU24_quality_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=sample,
    MemAvailable_bytes=memory,disk_free_bytes=disk,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and memory>=80*2**30 and disk>=8*2**30
preflight=A/'GPU24_quality_preflight_v1.json';write(preflight,dict(plan=ref(path),manifest=ref(manifest),admission=ref(admission),cost_review=ref(cost),CPU_validation=ref(validation),preparer=ref(archive),
    MFU_qualified=False,training_quality_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job)
print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),FIFO_preserved=True)),flush=True)
run=subprocess.run([sys.executable,str(H/'restart_20261019_retained/large_sft50_watch_GPU24_quality_v1.py')],cwd=R,timeout=21600)
assert run.returncode==0,'Inspect retained evaluator/reader failure; do not repeat successful GPU work'
