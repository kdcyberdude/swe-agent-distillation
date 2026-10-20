"""Bound actual input capture before any proposed host-codec optimization."""
import hashlib,json,os,shutil,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_host_MLP_capture as worker,large_sft_fresh_host_MLP_capture_readout as reader
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def read(p):return json.loads(Path(p).read_text())
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
def available():return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
label='large-sft50-GPU2-host-MLP-capture-20261020-v1';old_label='large-sft50-async-diagnostics-model-20261020-v1'
assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
control=queue.DEFAULT_QUEUE/'jobs'/old_label;control_plan=A/(old_label+'.plan.json');control_readout=A/'async_model_readout_v1.json'
plan=read(control_plan);worker.parent.validate_plan(plan)
for path,digest in plan['source_sha256'].items():assert sha(path)==digest,('Unreviewed original-source drift',path)
failure=A/'async_sustained_seed7_first_failure_v1.json';partial=read(failure)
assert partial['partial_training']['completed_measured_updates']==10 and not partial['MFU_qualified']
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
why='Originalfull600attemptstoppedafter10updateswhenGPU0collectorcorrectlyrejectednewgraphicsPID7872fromGPU6ComfyUIservice;no600/counter/qualityendpointexistsandunrelatedservice/guardremainunchanged. Partial10updates48.263percentneed1.899secondsperupdatefor50. GPU2recordeddecoderspansgrewmostversusshort50.30pilot;spansareNOTkernel-only. GPU2storesfiveMLPlayers0/1/2/3/5asrawBF16onCPU,withlargegate/up/downtransfers;existingintegerMLPcodecusedonGPU4/6/7/8providesbit-preservingcandidate,butnewhostcodecdoesnotexistorhaveacostpass. ExistingGPU2VJPinputsaregradients,nottheseactivationfields;differentlayerscannotjustifyactualcompression/copycost. Cheapestmissinginputsareoneactual1024-rowgate/up/downrecordforeachof5raw-hostlayersfromresetwarmdoc0,about472.5MiBtotal,nofrozenweights. Capturebywrappingexistingcache.putafteritsoriginalcall;fulltrainingmath/cacheplacement/source/seed/masks/AVG6/clip/Adamandalloriginal3finite/SHA/18gradientfiles/880replicaendpointchecksremain. SynchronousCPUcopiesandfilewritesoccuronlyduringresetwarmup;noresidentGPUclones,atmost~200MiBadditionaltemporaryCPUstoragebefore164GiBhostcap. Same720worker780controller810queue/26CPU2math/original22/28GiBGPUcaps/all0-5exclusive/no6/180GiBMemAvailableguard. CPU3passed.43sworker/domain/recipe/readerchecks;unique1209historicalnotafreshsuite. Retainedinputscalarlayoutandall5finiteBF16filesmustclosebeforeanyinteger-codec/copycostscreen. InstrumentedcaptureisEXCLUDEDfromMFUpromotion. Nohost-codecimplementation,arithmeticchange,hardware-limitclaimorqualityevaluationadmitted. AppendFIFOafterexistingowners;quiet60sownterminalwatcher.'
cost=A/'host_MLP_capture_cost_review_v1.json';write(cost,dict(decision=why,control=ref(control_readout),failed_sustained=ref(failure),
    worker_seconds=720,controller_seconds=780,queue_seconds=810,host_GiB=164,CPU_threads=26,math_threads=2,
    selected_layers=list(worker.LAYERS),captured_rows=1024,selected_fields=list(worker.FIELDS),captured_document=0,reset_warmup_only=True,
    CPU_tests='3passed0.43s',historical_unique_tests=1209,performance_promotion_allowed=False,host_codec_qualified=False,MFU_qualified=False))
paths={archive,Path(worker.__file__),Path(reader.__file__),cost,failure,control_plan,control_readout,control/'job.json',control/'receipt.json',
    H/'test_large_sft_fresh_host_MLP_capture.py',H/'restart_20261019_retained/large_sft50_watch_host_MLP_capture_v1.py'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
sources={**plan['source_sha256'],**{str(path):sha(path) for path in paths}}
path=A/(label+'.plan.json');manifest=A/(label+'.manifest.json')
plan.update(schema='large_sft_fresh_host_MLP_capture_plan_v1',job_label=label,plan_path=str(path),queue_directory=str(queue.DEFAULT_QUEUE/'jobs'/label),
    artifact_directory=str(A/label),source_sha256=sources,decision=why,host_MLP_control_plan=ref(control_plan),host_MLP_control_readout=ref(control_readout))
worker.validate_plan(plan);write(path,plan)
job=read(control/'job.json');job.update(label=label,decision=why,source_sha256={**sources,str(path):sha(path)})
job['command']=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(path),'--output','{output}']
queue.validate(job);write(manifest,job)
began=time.monotonic();print(json.dumps(dict(preparer_PID=os.getpid(),label=label,poll_seconds=60)),flush=True)
while available()<180*2**30:
    assert time.monotonic()-began<1800,'Prepared input capture retained;180GiB admission guard did not clear'
    time.sleep(60)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
memory=available();disk=shutil.disk_usage(A).free
admission=A/'host_MLP_capture_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners,
    MemAvailable_bytes=memory,disk_free_bytes=disk,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and memory>=180*2**30 and disk>=16*2**30
preflight=A/'host_MLP_capture_preflight_v1.json';write(preflight,dict(plan=ref(path),manifest=ref(manifest),admission=ref(admission),cost_review=ref(cost),
    actual_host_MLP_inputs_retained=False,performance_promotion_allowed=False,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job);print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),FIFO_preserved=True)),flush=True)
run=subprocess.run([sys.executable,str(H/'restart_20261019_retained/large_sft50_watch_host_MLP_capture_v1.py')],cwd=R,timeout=21600)
assert run.returncode==0,'Inspect retained input-capture/reader; do not repeat successful GPU work'
