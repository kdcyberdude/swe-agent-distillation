"""Screen actual packet-observer coverage after the closed above50 pilot."""
import hashlib,json,os,shutil,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_async_completion_model as worker,large_sft_fresh_async_completion_readout as auditor
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def read(p):return json.loads(Path(p).read_text())
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
def available():return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
label='large-sft50-async-completion-model-20261020-v1';old_label='large-sft50-async-diagnostics-model-20261020-v1'
assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
control=queue.DEFAULT_QUEUE/'jobs'/old_label;control_plan=A/(old_label+'.plan.json');control_readout=A/'async_model_readout_v1.json'
plan=read(control_plan);worker.parent.validate_plan(plan)
for path,digest in plan['source_sha256'].items():assert sha(path)==digest,('Unreviewed original-source drift',path)
proof=read(control_readout);assert proof['passed'] and proof['measured_loop_MFU_percent']>50
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
why='Closedasynchronous-diagnosticpilotexceeds50short-MFUwithalloriginalfinite/SHA/change/18gradientfilesandreplicated880statechecks. Preservealltrainingmath/kernels/schedule/cache47/objective/seed7/2updatesandalloriginaldiagnostics. Attachconservativecurrent-streamcompletionobserveraroundexistingforward/backward/headpacketsbeforewarmup;closeafteroriginalfinalCUDA/resourcejoin. All4620packetsmustexpandto46092naturalnativeoperationsacrosssixranks. Realfreshall6genericcompletionwitnesspassed768event/DtoH/owning-devicetestsandtestedObserverSHAispinned;itdoesnotproveactualpacketcoverage/modelobserveroverhead. CPU3passed.33splusonechangedadmissiontestrepeated.33s,unique1184. Cheapestneededcheckbefore600secondcounterrunisthesame2-updatepilotwithobserver. Original720worker780controller810queue/164host/26CPU2math/22-and28GPUcapsplus32MiBmargin/all0-5exclusive/no6;actualnewobservedmemoryandtimingmustclose. All18gradientfilesremain;nofrozenexports. No600/counter/longerseed/wholejobqualificationfromshortscreen. AppendFIFOandquiet60sownterminalwatcher.'
cost=A/'async_completion_cost_review_v1.json';write(cost,dict(decision=why,unobserved_control=ref(control_readout),
    generic_completion_witness=ref(A/'fresh_completion_readout_v2.json'),worker_seconds=720,controller_seconds=780,queue_seconds=810,
    host_GiB=164,CPU_threads=26,math_threads=2,CPU_tests='3passed0.33s; changedadmission1passed2deselected0.33s',historical_unique_tests=1184,
    arithmetic_changed=False,all_original_diagnostics_retained=True,actual_model_observer_coverage_and_cost_qualified=False,MFU_qualified=False))
paths={archive,Path(worker.__file__),Path(auditor.__file__),Path(worker.completion.__file__),Path(worker.completion.completion.__file__),cost,
    control_plan,control_readout,control/'job.json',control/'receipt.json',A/'fresh_completion_readout_v2.json',
    H/'test_large_sft_fresh_async_completion_model.py',H/'restart_20261019_retained/large_sft50_watch_async_completion_v1.py'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
sources={**plan['source_sha256'],**{str(path):sha(path) for path in paths}}
path=A/(label+'.plan.json');manifest=A/(label+'.manifest.json')
plan.update(schema='large_sft_fresh_async_completion_plan_v1',job_label=label,plan_path=str(path),queue_directory=str(queue.DEFAULT_QUEUE/'jobs'/label),
    artifact_directory=str(A/label),source_sha256=sources,decision=why,completion_control_plan=ref(control_plan),completion_control_readout=ref(control_readout),
    fresh_completion_witness=ref(A/'fresh_completion_readout_v2.json'))
worker.validate_plan(plan);write(path,plan)
job=read(control/'job.json');job.update(label=label,decision=why,source_sha256={**sources,str(path):sha(path)})
job['command']=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(path),'--output','{output}']
queue.validate(job);write(manifest,job)
began=time.monotonic();print(json.dumps(dict(preparer_PID=os.getpid(),label=label,poll_seconds=60)),flush=True)
while available()<180*2**30:
    assert time.monotonic()-began<1800,'Prepared observer pilot retained;180GiB admission guard did not clear'
    time.sleep(60)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
memory=available();disk=shutil.disk_usage(A).free
admission=A/'async_completion_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners,
    MemAvailable_bytes=memory,disk_free_bytes=disk,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and memory>=180*2**30 and disk>=16*2**30
preflight=A/'async_completion_preflight_v1.json';write(preflight,dict(plan=ref(path),manifest=ref(manifest),admission=ref(admission),cost_review=ref(cost),
    actual_model_observer_coverage_and_cost_qualified=False,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job);print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),FIFO_preserved=True)),flush=True)
run=subprocess.run([sys.executable,str(H/'restart_20261019_retained/large_sft50_watch_async_completion_v1.py')],cwd=R,timeout=21600)
assert run.returncode==0,'Inspect retained receipt/reader; do not repeat successful GPU work'
