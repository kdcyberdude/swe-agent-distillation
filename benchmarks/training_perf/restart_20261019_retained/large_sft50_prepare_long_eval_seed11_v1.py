"""Append native scoring of the retained longer endpoint after its native control."""
import hashlib,json,shutil,subprocess,sys,uuid
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_long_retained_quality as worker,large_sft_fresh_long_retained_quality_readout as reader
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def read(p):return json.loads(Path(p).read_text())
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
label='large-sft50-long-eval-seed11-20261020-v1';native_label='large-sft50-native-long-quality-seed11-20261020-v1'
assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
candidate=queue.DEFAULT_QUEUE/'jobs/large-sft50-async-sustained-seed11-20261020-v1';native=queue.DEFAULT_QUEUE/'jobs'/native_label
assert (native/'job.json').is_file(),'Append evaluation after the already admitted exact native control'
old_path=A/(native_label+'.plan.json');old=read(old_path);worker_native=reader.native.runner
worker_native.validate_plan(old)
assert read(native/'job.json')['source_sha256'][str(old_path)]==sha(old_path)
for path,digest in old['source_sha256'].items():assert sha(path)==digest,('Unreviewed original-source drift',path)
proof=read(A/'async_sustained_seed11_readout_v1.json');assert proof['passed'] and proof['actual_GPU_execution_source_and_all_update_diagnostics_verified']
updates=proof['updates'];assert proof['seed']==old['seed']==11 and updates==old['updates'] and updates in (12,13)
endpoint=candidate/'worker';metadata=endpoint/'rank0.training-state.json';payload=endpoint/'rank0.training-state.safetensors'
actual=reader.native_reader.payload(endpoint,read(metadata),updates)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
why='Theactualcommon600candidateandalllongerupdate/finite/SHA/owned-file/880replica/sourcechecksareclosed;heldoutqualityatitsactual12/13seed11endpointisunknown. Scorethealreadyretainedexactadaptersoncewithunchangedoriginalcommon-native44example23repo2850targetpolicyandscorerSHA. Appendafteralreadyadmittedsame-seed/actual-updateoriginalnativecontrol;itsactualscoringmustclosebeforepairedCPUreaderclaim. Noadditionaltraining,backward,Adamstatecreationorupdates;retainedAdamstateischeckedonCPUbutnotrestoredtoGPU. Exactall220adapterrestoreandall60frozencp-scalarchecksremain. Default22GiBTorch/24GiBboardcaps/all0-5exclusive/no6/26CPU4math;freshnative2+qualityactual24.281GiBhostjustifies64GiBhost/80GiBadmissionguard.600worker630controller660queue;actualpriorshortretainedeval64.61s. CPU3passed.48sforalloriginalscorer/restorechecksandseed7/11actualstepidentitywithoutconfusing20-updatecap. Allcandidatepayload/metadataandnativeplansourceSHAspinned. Noartifactexportbeyondscore/diagnostics. Thispairedseed11endpointalonecannotqualifyboth-seedlongerqualityorwholejobenergy/time. AppendFIFO;quiet60sownterminalwatcher.'
cost=A/'long_eval_seed11_cost_review_v1.json';write(cost,dict(schema='large_sft_long_retained_quality_cost_v1',decision=why,
    candidate_control=ref(A/'async_sustained_seed11_readout_v1.json'),native_plan=ref(old_path),native_job=ref(native/'job.json'),
    worker_seconds=600,controller_seconds=630,queue_seconds=660,host_GiB=64,MemAvailable_guard_GiB=80,Torch_allocator_GiB_each=22,queue_GPU_cap_GiB_each=24,
    quality_policy=reader.quality.POLICY,evaluation_seed=11,completed_source_updates=updates,updates=0,CPU_checked_exact_endpoint=actual,
    model_export_policy='none_evaluation_only',MFU_qualified=False,training_quality_qualified=False))
paths={archive,Path(worker.__file__),Path(reader.__file__),cost,metadata,payload,old_path,native/'job.json',candidate/'job.json',candidate/'receipt.json',
    A/'async_sustained_seed11_readout_v1.json',H/'test_large_sft_fresh_long_retained_quality.py',
    H/'restart_20261019_retained/large_sft50_watch_long_eval_seed11_v1.py'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
sources={**old['source_sha256'],**{str(path):sha(path) for path in paths}}
path=A/(label+'.plan.json');manifest=A/(label+'.manifest.json')
plan=dict(schema='large_sft_long_retained_common_native_quality_plan_v1',job_label=label,plan_path=str(path),queue_directory=str(queue.DEFAULT_QUEUE/'jobs'/label),artifact_directory=str(A/label),
    mode='evaluation_only',attention='common_native',updates=0,minimum_seconds=0,evaluation_seed=11,GPU_UUIDs=old['GPU_UUIDs'],operation=old['operation'],
    checkpoint_identity=old['checkpoint_identity'],expected_checkpoint_layer_scalar_sha256=old['expected_checkpoint_layer_scalar_sha256'],
    inputs=old['inputs'],quality_fixture=old['quality_fixture'],root_admission=dict(admitted=True,attempt_id=uuid.uuid4().hex),
    candidate_job=str(candidate),native_control_job=str(native),quality_qualification_user_decision=old['quality_qualification_user_decision'],
    retained_state=dict(metadata=ref(metadata),payload=ref(payload),adapter_sha256=actual['adapter_sha256'],completed_measured_updates=updates),
    cost=dict(worker_seconds=600,controller_seconds=630,host_max_ram_gib=64,allocator_bytes={str(rank):22*2**30 for rank in range(6)}),
    model_export_policy='none_evaluation_only',source_sha256=sources,decision=why)
worker.validate_plan(plan);write(path,plan)
job=dict(label=label,kind='performance',gpus=list(range(6)),cpu_threads=26,worker_threads=4,max_ram_gib=64,timeout_seconds=660,
    max_gpu_memory_mib={str(rank):24*1024 for rank in range(6)},environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8','PYTORCH_ALLOC_CONF':'','PYTORCH_CUDA_ALLOC_CONF':''},
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(path),'--output','{output}'],source_sha256={**sources,str(path):sha(path)},decision=why)
queue.validate(job);write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
memory=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024;disk=shutil.disk_usage(A).free
admission=A/'long_eval_seed11_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners,
    MemAvailable_bytes=memory,disk_free_bytes=disk,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and memory>=80*2**30 and disk>=8*2**30
preflight=A/'long_eval_seed11_preflight_v1.json';write(preflight,dict(plan=ref(path),manifest=ref(manifest),admission=ref(admission),cost_review=ref(cost),
    MFU_qualified=False,training_quality_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job);print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),FIFO_preserved=True)),flush=True)
run=subprocess.run([sys.executable,str(H/'restart_20261019_retained/large_sft50_watch_long_eval_seed11_v1.py')],cwd=R,timeout=21600)
assert run.returncode==0,'Inspect retained evaluator/reader; do not repeat successful GPU work'
