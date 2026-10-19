import ast,hashlib,inspect,json,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_model as worker
from benchmarks.training_perf import large_sft_expandable_NCCL_canary as allocator
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,d):
    with p.open('x') as f:f.write(json.dumps(d,indent=2,allow_nan=False)+'\n')
old_label='large-sft50-fresh-model-20261019-v1';label='large-sft50-fresh-model-20261019-v2'
old_job=queue.DEFAULT_QUEUE/'jobs'/old_label;old_plan=A/(old_label+'.plan.json')
receipt=read(old_job/'receipt.json');assert receipt['reason']=='completed' and receipt['exit_code']==1
assert all(not Path('/proc/'+str(read(p)['pid'])).exists() for p in (old_job/'worker').glob('rank*.boot.json'))
plan_path=A/(label+'.plan.json');manifest=A/(label+'.manifest.json');assert not plan_path.exists() and not manifest.exists()
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as f:f.write(Path(__file__).read_bytes())
plan=read(old_plan);sources=plan['source_sha256']
allowed={str(H/name) for name in ('large_sft_fresh_model.py','test_large_sft_fresh_model.py')}
for name,digest in sources.items():
    if name not in allowed:assert sha(name)==digest,('Unreviewed source drift',name)
sources={name:sha(name) if name in allowed else digest for name,digest in sources.items()}
sources.update({str(p):sha(p) for p in [archive,old_job/'job.json',old_job/'receipt.json',old_job/'worker/summary.json',old_job/'worker/torchrun.log']})
version=R/'benchmarks/.venv/lib/python3.12/site-packages/torch/version.py';namespace={};exec(compile(version.read_text(),str(version),'exec'),namespace)
plan.update(job_label=label,plan_path=str(plan_path),queue_directory=str(queue.DEFAULT_QUEUE/'jobs'/label),artifact_directory=str(A/label),
    source_sha256=sources,allocator_configuration=allocator.CONFIG,expandable_allocator_torch_commit=namespace['git_version'])
plan['decision']='Correctonlymissingfreshplanallocator_configurationandexpandable_allocator_torch_commitafter12.224sstartupfailurewith0updates. Preservefailedjob/logs/sources,actualstandaloneweightcostfailure,andallpreviouscomponentproofs. AddCPUearlyallocatorABIvalidationandexecuteactualallocatorhookonCPUfacadeinthefocusedregression. ASTcheckdirectruntimeplanfieldsbeforeGPU. Allotherrecipe/sourcebytes/caps720worker780controller810queue/164GiBhost/22and28GiBcombinedGPU+32MiBmargin/26CPU2math/originalTorchVJPs/2measuredupdatesunchanged. No frozenweightexports/noMFUorqualityclaim. AppendFIFO;quiet60sownreceiptwatcherandadmission/completionresourcechecks.'
required=set()
for source in [worker.source(),inspect.getsource(worker.parent._worker.__globals__['_record_allocator']),inspect.getsource(worker.base.controller),inspect.getsource(worker.parent.parent.parent.programs),inspect.getsource(worker.parent.parent.parent.external_KV)]:
    for node in ast.walk(ast.parse(source)):
        if isinstance(node,ast.Subscript) and isinstance(node.value,ast.Name) and node.value.id=='plan' and isinstance(node.slice,ast.Constant) and isinstance(node.slice.value,str):required.add(node.slice.value)
assert required<=set(plan)|{'_checkpoint_identity_verified'},required-set(plan)
worker.validate_plan(plan);write(plan_path,plan)
job=read(old_job/'job.json');job.update(label=label,decision=plan['decision'],source_sha256={**sources,str(plan_path):sha(plan_path)})
job['command']=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(plan_path),'--output','{output}']
queue.validate(job);write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
admission=A/'fresh_model_admission_v2.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners,
    MemAvailable_bytes=available,disk_free_bytes=shutil.disk_usage(A).free,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and available>=180*2**30 and shutil.disk_usage(A).free>=16*2**30
preflight=A/'fresh_model_preflight_v2.json';write(preflight,dict(manifest=ref(manifest),plan=ref(plan_path),admission=ref(admission),previous_failed_job=ref(old_job/'job.json'),
    previous_failure='Common allocator metadata missing before optimizer updates; no memory/arithmetic failure claim.',only_runtime_plan_changes=['allocator_configuration','expandable_allocator_torch_commit'],
    direct_runtime_required_plan_fields=sorted(required),CPU_validation='1passed5deselected0.29s actualallocatorhookandearlymissing/mismatchguards',historical_unique_pytest_aggregate=1045,
    unchanged_unreviewed_source_drift_rejected=True,model_memory_admitted=False,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job)
print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),running=status['running'],pending=status['pending'],FIFO_preserved=True)))
