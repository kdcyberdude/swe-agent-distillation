"""Admit one bounded sustained run after actual above50 observer coverage."""
import hashlib,json,os,shutil,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_async_sustained_run as worker,large_sft_fresh_async_sustained_readout as auditor
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def read(p):return json.loads(Path(p).read_text())
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
def available():return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
label='large-sft50-async-sustained-seed7-20261020-v1';old_label='large-sft50-async-completion-model-20261020-v1'
assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
control=queue.DEFAULT_QUEUE/'jobs'/old_label;control_plan=A/(old_label+'.plan.json');control_readout=A/'async_completion_readout_v1.json'
plan=read(control_plan);worker.parent.validate_plan(plan)
for path,digest in plan['source_sha256'].items():assert sha(path)==digest,('Unreviewed original-source drift',path)
proof=read(control_readout);assert proof['passed'] and proof['measured_loop_MFU_percent']>50 and proof['actual_packet_completion_GPU_execution_verified']
pair=A/'async_model_exact_control_pair_v1.json';exact=read(pair);assert exact['all18_owned_gradient_tensor_words_equal'] and exact['all880_endpoint_tensor_words_equal']
ready=A/'counter_CPU_readiness_v2.json';counter=read(ready);assert counter['all_offline_checks_passed'] and counter['GPU_calls']==0
for item in [counter['collector_source'],counter['binary'],counter['build'],*counter['libraries'],counter['loaded_driver']]:assert sha(item['path'])==item['sha256']
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
why='Actualunobserved50.201284percentandobserved50.304022percentshortpilotspassalloriginalfinite/Adam/SHA/owned-file/replica/storage/lifetimechecks. Observeraccountsfor4620packetsand46092nativeoperationswithouthelper/replay/padcredit;actualpeakhost157.0718GiB. Asyncpreservationcomparisonall18gradientwordsandall880adapter/Adamtensorsmatchretainedtwo-cardcontrol,soitsmatchedseed7/update2nativequalitypassappliestothesameendpoint. Full600seconds/alltenminutes/counters/energy/longerqualityremainunproven;cheapershort/API/CPUproofcannotestablishthem. Runseed7unchangedmath/cache47/globalbatch6/192830tokens/2027targets/rank32/nativeAVG6/clip1/Adam1e-5. Preserveallper-updatechecksandownedfileswithboundedtwohostslots;explicitexactCPU-auditinitialbytesandall60checkpointscalarsrequired. Stopfirstcompletedall6commonpostwarm600seconds,max20realupdates;expect12-13at~52.5seconds,notaguarantee. Worker1220/controller1280/queue1310seconds;originalcollector1280maximumand20ms65000sample/256MiBimages/1GiBRSS/120CPUlimitsunchanged. Original164GiBtrainerlimitplus6GiBcollectorandcontrollerallowancefitsreviewed176GiBqueuecap;192GiBMemAvailableguard. OriginalGPUcapsunchanged,collectorCUDAcontextoverheadunprovenandmustobeythosecaps. All6collectorsreadybeforerelease;strictoriginalcounterreader,allnativeDRAM/PCIeR/Wandcumulativeboardenergysame600+all10minutes. No31Bmodelexport;onlysharedadapter/Adammatchedendpointanddiagnosticfiles(~6GiBfor13updates),2TBdiskfreepreviously. CPUlongworker3passed.33s/controller2passed.64s/reader2passed.34s;uniquehistorical1191notafreshsuite. Generalizeddeepreadercomponentalsovalidatedactualretainedsix-rank2-updatepayloadandexact49.60109485percentarithmetic,withoutclaimingnewruntimeoradmission. Genericcompletionandactualshortobserverproofsreused;noGPUduplicate. Longerqualityseeds7/11andwholejobtime-energy-to-equivalentqualityarefuturechecks,notclaimed. AppendFIFO;quiet60sownterminalwatcher.'
cost=A/'async_sustained_seed7_cost_review_v1.json';write(cost,dict(job_label=label,seed=7,decision=why,admit_one_bounded_sustained_run=True,
    worker_seconds=1220,controller_seconds=1280,queue_seconds=1310,trainer_host_GiB=164,queue_host_GiB=176,
    actual_observer_control=ref(control_readout),short_exact_preservation=ref(pair),counter_CPU_readiness=ref(ready),
    all_original_diagnostics_retained=True,CPU_tests='worker3passed0.33s; controller2passed0.64s; reader2passed0.34s',historical_unique_tests=1191,
    matched_longer_quality_qualified=False,whole_job_equivalent_quality_qualified=False,MFU_qualified=False))
paths={archive,Path(worker.__file__),Path(worker.worker.__file__),Path(auditor.__file__),cost,control_plan,control_readout,control/'job.json',control/'receipt.json',pair,ready,
    A/'matched_initial_adapter_CPU_audit_v1.json',H/'research/baseline32k-large-SFT600-observer-query600-readout-v1.py',
    H/'test_large_sft_fresh_async_sustained_worker.py',H/'test_large_sft_fresh_async_sustained_run.py',H/'test_large_sft_fresh_async_sustained_readout.py',
    H/'restart_20261019_retained/large_sft50_watch_async_sustained_seed7_v1.py'}
for item in [counter['collector_source'],counter['binary'],counter['build'],*counter['libraries']]:
    path=Path(item['path']);
    if path.is_relative_to(R):paths.add(path)
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
audit=read(A/'matched_initial_adapter_CPU_audit_v1.json')
for name in ('metadata','native_initializer'):paths.add(Path(audit[name]['path']))
sources={**plan['source_sha256'],**{str(path):sha(path) for path in paths}}
path=A/(label+'.plan.json');manifest=A/(label+'.manifest.json')
plan.update(schema='large_sft_fresh_async_sustained_plan_v1',job_label=label,plan_path=str(path),queue_directory=str(queue.DEFAULT_QUEUE/'jobs'/label),
    artifact_directory=str(A/label),source_sha256=sources,decision=why,seed=7,mode='sustained',minimum_seconds=600,updates=20,cost=dict(worker.COST),
    stopping_policy='first_all6_common600_after_warmup_max20_updates',sustained_control_plan=ref(control_plan),sustained_control_readout=ref(control_readout),
    sustained_cost_review=ref(cost),matched_initial_adapter_CPU_audit=ref(A/'matched_initial_adapter_CPU_audit_v1.json'))
worker.validate_plan(plan);write(path,plan)
job=read(control/'job.json');job.update(label=label,decision=why,max_ram_gib=176,timeout_seconds=1310,source_sha256={**sources,str(path):sha(path)})
job['command']=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(path),'--output','{output}']
queue.validate(job);write(manifest,job)
began=time.monotonic();print(json.dumps(dict(preparer_PID=os.getpid(),label=label,poll_seconds=60)),flush=True)
while available()<192*2**30:
    assert time.monotonic()-began<1800,'Prepared sustained run retained;192GiB admission guard did not clear'
    time.sleep(60)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
memory=available();disk=shutil.disk_usage(A).free
admission=A/'async_sustained_seed7_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners,
    MemAvailable_bytes=memory,disk_free_bytes=disk,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and memory>=192*2**30 and disk>=20*2**30
preflight=A/'async_sustained_seed7_preflight_v1.json';write(preflight,dict(plan=ref(path),manifest=ref(manifest),admission=ref(admission),cost_review=ref(cost),
    actual_sustained_counter_and_energy_qualified=False,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job);print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),FIFO_preserved=True)),flush=True)
run=subprocess.run([sys.executable,str(H/'restart_20261019_retained/large_sft50_watch_async_sustained_seed7_v1.py')],cwd=R,timeout=21600)
assert run.returncode==0,'Inspect retained receipt/reader; do not repeat successful GPU work'
